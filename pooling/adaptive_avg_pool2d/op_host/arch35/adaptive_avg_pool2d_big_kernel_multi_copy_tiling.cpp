/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_big_kernel_multi_copy_tiling.cpp
 * \brief
 */

#include <sstream>

#include "adaptive_avg_pool2d_big_kernel_multi_copy_tiling.h"

namespace optiling {

static constexpr int64_t ADAPTIVE_AVG_POOL2D_BIG_KERNEL_THERSHOLD = 128;
static constexpr int64_t UB_MAX_INDICES_USE_COUNT = 1024;
static constexpr int64_t BUFFER_NUM = 2;
static constexpr int64_t FLOAT16_BYTES = 2;
static constexpr int64_t FLOAT32_BYTES = 4;
static constexpr int64_t STORE_ADD_SIZE = 1024;
static constexpr int64_t UB_BLOCK_BYTES = 32;
static constexpr int64_t METADATA_BUFFER_COUNT = 5;
static constexpr int64_t SINGLE_METADATA_BUFFER_BYTES = 256;
static constexpr int64_t SEARCH_STAGE_INIT = 0;
static constexpr int64_t SEARCH_STAGE_NC = 1;
static constexpr int64_t SEARCH_STAGE_H = 2;
static constexpr int64_t SEARCH_STAGE_W = 3;

namespace {
const char* GetSearchStageName(int64_t stage)
{
    switch (stage) {
        case SEARCH_STAGE_NC:
            return "NC";
        case SEARCH_STAGE_H:
            return "H";
        case SEARCH_STAGE_W:
            return "W";
        default:
            return "INIT";
    }
}

int64_t GetDtypeBytes(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
}
} // namespace

ge::graphStatus AdaptiveAvgPool2dBigKernelMultiCopyTiling::CheckOutputDtypeInfo()
{
    auto opNodeName = context_->GetNodeName();
    auto outputDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    auto outputDtype = outputDesc->GetDataType();
    OP_CHECK_IF((outputDtype != ge::DT_FLOAT && outputDtype != ge::DT_FLOAT16 && outputDtype != ge::DT_BF16),
        OP_LOGE(opNodeName, "output datatype only supports float, float16, bfloat16"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

int64_t AdaptiveAvgPool2dBigKernelMultiCopyTiling::CalKernelSize(int64_t inSize, int64_t outSize)
{
    return static_cast<int64_t>(CalKernelSizeOneDimMax(inSize, outSize));
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::IsCapable()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopyTiling IsCapable check.");
    tilingInfo_.kernelMaxH = CalKernelSize(input_.hIn, input_.hOut);
    tilingInfo_.kernelMaxW = CalKernelSize(input_.wIn, input_.wOut);
    tilingInfo_.kernelMaxHW = tilingInfo_.kernelMaxH * tilingInfo_.kernelMaxW;
    const bool isBigKernel = tilingInfo_.kernelMaxHW >= ADAPTIVE_AVG_POOL2D_BIG_KERNEL_THERSHOLD;
    if (!isBigKernel) {
        OP_LOGD(context_->GetNodeName(),
            "AdaptiveAvgPool2dBigKernelMultiCopyTiling IsCapable check: false, kernelMaxHW=%ld below threshold=%ld.",
            tilingInfo_.kernelMaxHW,
            ADAPTIVE_AVG_POOL2D_BIG_KERNEL_THERSHOLD);
        return false;
    }

    // Multi-copy must at least be able to hold the minimal 1x1x1 tile. If even one output
    // window cannot fit in the modeled UB budget, this template cannot work and should fall
    // back to the original big-kernel path.
    DoBufferCalculate(1, 1, 1);
    const bool minTileUbOk = IsMeetUBSize();
    OP_LOGD(context_->GetNodeName(),
        "AdaptiveAvgPool2dBigKernelMultiCopyTiling IsCapable check: %s, kernelMaxHW=%ld, minTile=1x1x1, "
        "totalBufferBytes=%ld, ubSize=%lu.",
        minTileUbOk ? "true" : "false",
        tilingInfo_.kernelMaxHW,
        tilingInfo_.totalBufferBytes,
        input_.ubSize);
    bool isCapable = minTileUbOk;
    return isCapable;
}

uint64_t AdaptiveAvgPool2dBigKernelMultiCopyTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_BIG_KERNEL_MULTI_COPY, TPL_INT32_UINT32);
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::InitLegacyBlockTiling()
{
    tilingInfo_.totalIdx = input_.nIn * input_.cIn * input_.hOut * input_.wOut;
    tilingInfo_.blockFactor = tilingInfo_.totalIdx / input_.coreNum;
    tilingInfo_.blockTail = tilingInfo_.totalIdx % input_.coreNum;

    if (tilingInfo_.blockFactor == 0) {
        tilingInfo_.coreNums = tilingInfo_.totalIdx;
    } else {
        tilingInfo_.coreNums = input_.coreNum;
    }

    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    auto xDtypeSize = input_.xDtype == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    int64_t ubAvailable = input_.ubSize - xDtypeSize * UB_MAX_INDICES_USE_COUNT - FLOAT32_BYTES * STORE_ADD_SIZE;
    int64_t defaultMaxSize = Ops::Base::FloorAlign(ubAvailable / BUFFER_NUM, vRegSize);
    tilingInfo_.maxCount = defaultMaxSize / FLOAT32_BYTES;
    tilingInfo_.batchCount = tilingInfo_.maxCount / tilingInfo_.kernelMaxHW;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::InitStageOneRuleTile()
{
    const int64_t nc = input_.nIn * input_.cIn;
    tilingInfo_.ncInner = nc;
    tilingInfo_.ncOuter = 1;
    tilingInfo_.ncTail = nc;
    tilingInfo_.hInner = input_.hOut;
    tilingInfo_.hOuter = 1;
    tilingInfo_.hTail = input_.hOut;
    tilingInfo_.wInner = input_.wOut;
    tilingInfo_.wOuter = 1;
    tilingInfo_.wTail = input_.wOut;
    tilingInfo_.totalBaseBlockNum = 1;
    tilingInfo_.normalCoreProcessNum = 1;
    tilingInfo_.usedCoreNum = 1;
    tilingInfo_.tailCoreProcessNum = 1;
    tilingInfo_.searchStage = SEARCH_STAGE_INIT;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::DoBufferCalculate(int64_t ncInner, int64_t hInner, int64_t wInner)
{
    const int64_t inputDtypeBytes = GetDtypeBytes(input_.xDtype);
    auto outputDesc = context_->GetOutputDesc(0);
    const int64_t outputDtypeBytes = outputDesc == nullptr ? inputDtypeBytes : GetDtypeBytes(outputDesc->GetDataType());
    const int64_t ubBlockSize = std::max<int64_t>(Ops::Base::GetUbBlockSize(context_), UB_BLOCK_BYTES);
    const int64_t tileOutputBytes = Ops::Base::CeilAlign(ncInner * hInner * wInner * outputDtypeBytes, ubBlockSize);

    tilingInfo_.wAlignedBytes = Ops::Base::CeilAlign(wInner * tilingInfo_.kernelMaxW * inputDtypeBytes, ubBlockSize);
    tilingInfo_.inputBufferBytes = ncInner * hInner * tilingInfo_.kernelMaxH * tilingInfo_.wAlignedBytes;
    tilingInfo_.inputBufferBytes = Ops::Base::CeilAlign(tilingInfo_.inputBufferBytes, ubBlockSize);
    tilingInfo_.outputBufferBytes = tileOutputBytes;
    tilingInfo_.singleMetadataBufferBytes = Ops::Base::CeilAlign(SINGLE_METADATA_BUFFER_BYTES, ubBlockSize);
    tilingInfo_.metadataBufferBytes = METADATA_BUFFER_COUNT * tilingInfo_.singleMetadataBufferBytes;
    tilingInfo_.totalBufferBytes = tilingInfo_.outputBufferBytes * BUFFER_NUM +
        tilingInfo_.inputBufferBytes * BUFFER_NUM + tilingInfo_.metadataBufferBytes;
    tilingInfo_.availableUbBytes = input_.ubSize - tilingInfo_.outputBufferBytes * BUFFER_NUM;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::DoBlockTiling()
{
    tilingInfo_.totalBaseBlockNum = tilingInfo_.ncOuter * tilingInfo_.hOuter * tilingInfo_.wOuter;
    tilingInfo_.normalCoreProcessNum = Ops::Base::CeilDiv(tilingInfo_.totalBaseBlockNum, static_cast<int64_t>(input_.coreNum));
    tilingInfo_.usedCoreNum = Ops::Base::CeilDiv(tilingInfo_.totalBaseBlockNum, tilingInfo_.normalCoreProcessNum);
    tilingInfo_.tailCoreProcessNum =
        tilingInfo_.totalBaseBlockNum - tilingInfo_.normalCoreProcessNum * (tilingInfo_.usedCoreNum - 1);
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::IsMeetUBSize() const
{
    return tilingInfo_.totalBufferBytes >= 0 && static_cast<uint64_t>(tilingInfo_.totalBufferBytes) <= input_.ubSize;
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::IsMeetTargetCoreNum(
    int64_t ncInner, int64_t hInner, int64_t wInner) const
{
    const int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    const int64_t hOut = static_cast<int64_t>(input_.hOut);
    const int64_t wOut = static_cast<int64_t>(input_.wOut);
    const int64_t coreNum = static_cast<int64_t>(input_.coreNum);
    const int64_t ncOuter = Ops::Base::CeilDiv(nc, ncInner);
    const int64_t hOuter = Ops::Base::CeilDiv(hOut, hInner);
    const int64_t wOuter = Ops::Base::CeilDiv(wOut, wInner);
    return ncOuter * hOuter * wOuter >= coreNum;
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::IsCandidateValid(
    const char* stage, int64_t ncInner, int64_t hInner, int64_t wInner)
{
    DoBufferCalculate(ncInner, hInner, wInner);
    const bool ubOk = IsMeetUBSize();
    const bool coreOk = IsMeetTargetCoreNum(ncInner, hInner, wInner);
    LogStageCandidate(stage, ncInner, hInner, wInner, ubOk, coreOk);
    return ubOk && coreOk;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::LogStageCandidate(
    const char* stage, int64_t ncInner, int64_t hInner, int64_t wInner, bool ubOk, bool coreOk) const
{
    const int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    const int64_t hOut = static_cast<int64_t>(input_.hOut);
    const int64_t wOut = static_cast<int64_t>(input_.wOut);
    const int64_t ncOuter = Ops::Base::CeilDiv(nc, ncInner);
    const int64_t hOuter = Ops::Base::CeilDiv(hOut, hInner);
    const int64_t wOuter = Ops::Base::CeilDiv(wOut, wInner);
    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dBigKernelMultiCopy stage=%s candidate: ncInner=%ld, hInner=%ld, wInner=%ld, "
        "ncOuter=%ld, hOuter=%ld, wOuter=%ld, ubOk=%s, coreOk=%s, wAlignedBytes=%ld, inputBufferBytes=%ld, "
        "outputBufferBytes=%ld, singleMetadataBufferBytes=%ld, metadataBufferBytes=%ld, totalBufferBytes=%ld, "
        "availableUbBytes=%ld",
        stage,
        ncInner,
        hInner,
        wInner,
        ncOuter,
        hOuter,
        wOuter,
        ubOk ? "true" : "false",
        coreOk ? "true" : "false",
        tilingInfo_.wAlignedBytes,
        tilingInfo_.inputBufferBytes,
        tilingInfo_.outputBufferBytes,
        tilingInfo_.singleMetadataBufferBytes,
        tilingInfo_.metadataBufferBytes,
        tilingInfo_.totalBufferBytes,
        tilingInfo_.availableUbBytes);
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::ApplyRuleTile(int64_t ncInner, int64_t hInner, int64_t wInner)
{
    const int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    const int64_t hOut = static_cast<int64_t>(input_.hOut);
    const int64_t wOut = static_cast<int64_t>(input_.wOut);
    tilingInfo_.ncInner = ncInner;
    tilingInfo_.hInner = hInner;
    tilingInfo_.wInner = wInner;
    tilingInfo_.ncOuter = Ops::Base::CeilDiv(nc, tilingInfo_.ncInner);
    tilingInfo_.hOuter = Ops::Base::CeilDiv(hOut, tilingInfo_.hInner);
    tilingInfo_.wOuter = Ops::Base::CeilDiv(wOut, tilingInfo_.wInner);

    const int64_t ncTail = nc % tilingInfo_.ncInner;
    const int64_t hTail = hOut % tilingInfo_.hInner;
    const int64_t wTail = wOut % tilingInfo_.wInner;
    tilingInfo_.ncTail = ncTail == 0 ? tilingInfo_.ncInner : ncTail;
    tilingInfo_.hTail = hTail == 0 ? tilingInfo_.hInner : hTail;
    tilingInfo_.wTail = wTail == 0 ? tilingInfo_.wInner : wTail;

    DoBlockTiling();
    DoBufferCalculate(ncInner, hInner, wInner);
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::TrySplitNC()
{
    const int64_t nc = input_.nIn * input_.cIn;
    const int64_t idealNcInner = Ops::Base::CeilDiv(nc, static_cast<int64_t>(input_.coreNum));
    const bool idealAccepted = IsCandidateValid("NC", idealNcInner, input_.hOut, input_.wOut);
    if (idealAccepted) {
        tilingInfo_.searchStage = SEARCH_STAGE_NC;
        ApplyRuleTile(idealNcInner, input_.hOut, input_.wOut);
        OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopy search hit NC stage.");
        return true;
    }

    if (idealNcInner != 1) {
        const bool fallbackAccepted = IsCandidateValid("NC-fallback", 1, input_.hOut, input_.wOut);
        if (fallbackAccepted) {
            int64_t bestNcInner = 1;
            int64_t left = 1;
            int64_t right = nc;
            while (left <= right) {
                const int64_t mid = left + (right - left) / 2;
                const bool accepted = IsCandidateValid("NC-binary", mid, input_.hOut, input_.wOut);
                if (accepted) {
                    bestNcInner = mid;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            tilingInfo_.searchStage = SEARCH_STAGE_NC;
            ApplyRuleTile(bestNcInner, input_.hOut, input_.wOut);
            OP_LOGI(context_->GetNodeName(),
                "AdaptiveAvgPool2dBigKernelMultiCopy search hit NC stage after binary refine: bestNcInner=%ld.",
                bestNcInner);
            return true;
        }
    }

    ApplyRuleTile(1, input_.hOut, input_.wOut);
    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dBigKernelMultiCopy NC stage exhausted at ncInner=1; keep NC state and continue to H.");
    return false;
}

bool AdaptiveAvgPool2dBigKernelMultiCopyTiling::TrySplitH()
{
    const int64_t hOut = static_cast<int64_t>(input_.hOut);
    for (int64_t hOuter = 2; hOuter <= hOut; ++hOuter) {
        const int64_t hInner = Ops::Base::CeilDiv(hOut, hOuter);
        const bool accepted = IsCandidateValid("H", 1, hInner, input_.wOut);
        if (accepted) {
            tilingInfo_.searchStage = SEARCH_STAGE_H;
            ApplyRuleTile(1, hInner, input_.wOut);
            OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopy search hit H stage.");
            return true;
        }
    }

    ApplyRuleTile(1, 1, input_.wOut);
    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dBigKernelMultiCopy H stage exhausted at hInner=1; keep NC/H state and continue to W.");
    return false;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::TrySplitW()
{
    const int64_t wOut = static_cast<int64_t>(input_.wOut);
    for (int64_t wOuter = 2; wOuter <= wOut; ++wOuter) {
        const int64_t wInner = Ops::Base::CeilDiv(wOut, wOuter);
        const bool accepted = IsCandidateValid("W", 1, 1, wInner);
        if (accepted) {
            tilingInfo_.searchStage = SEARCH_STAGE_W;
            ApplyRuleTile(1, 1, wInner);
            OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopy search hit W stage.");
            return;
        }
    }

    tilingInfo_.searchStage = SEARCH_STAGE_W;
    ApplyRuleTile(1, 1, 1);
    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dBigKernelMultiCopy W stage exhausted; keep minimal skeleton split for later stages.");
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::SearchBestTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopy SearchBestTiling start: NC -> H -> W.");
    if (TrySplitNC()) {
        return;
    }

    if (TrySplitH()) {
        return;
    }

    TrySplitW();
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::DoUBTiling()
{
    SearchBestTiling();
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::SetTilingData()
{
    AdaptivePool2dBigKernelMultiCopyTilingData* tilingData =
        context_->GetTilingData<AdaptivePool2dBigKernelMultiCopyTilingData>();
    tilingData->nc = input_.nIn * input_.cIn;
    tilingData->hInDim = input_.hIn;
    tilingData->wInDim = input_.wIn;
    tilingData->hOutDim = input_.hOut;
    tilingData->wOutDim = input_.wOut;
    tilingData->ncInner = tilingInfo_.ncInner;
    tilingData->ncOuter = tilingInfo_.ncOuter;
    tilingData->ncTail = tilingInfo_.ncTail;
    tilingData->hInner = tilingInfo_.hInner;
    tilingData->hOuter = tilingInfo_.hOuter;
    tilingData->hTail = tilingInfo_.hTail;
    tilingData->wInner = tilingInfo_.wInner;
    tilingData->wOuter = tilingInfo_.wOuter;
    tilingData->wTail = tilingInfo_.wTail;
    tilingData->totalBaseBlockNum = tilingInfo_.totalBaseBlockNum;
    tilingData->normalCoreProcessNum = tilingInfo_.normalCoreProcessNum;
    tilingData->usedCoreNum = tilingInfo_.usedCoreNum;
    tilingData->tailCoreProcessNum = tilingInfo_.tailCoreProcessNum;
    tilingData->blockFactor = tilingInfo_.blockFactor;
    tilingData->blockTail = tilingInfo_.blockTail;
    tilingData->totalIdx = tilingInfo_.totalIdx;
    tilingData->coreNums = tilingInfo_.coreNums;
    tilingData->maxCount = tilingInfo_.maxCount;
    tilingData->batchCount = tilingInfo_.batchCount;
    tilingData->inputBufferBytes = tilingInfo_.inputBufferBytes;
    tilingData->outputBufferBytes = tilingInfo_.outputBufferBytes;
    tilingData->metadataBufferBytes = tilingInfo_.singleMetadataBufferBytes;
}

void AdaptiveAvgPool2dBigKernelMultiCopyTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "template: adaptive_avg_pool2d_big_kernel_multi_copy";
    info << ", nc: " << input_.nIn * input_.cIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", ncInner/ncOuter/ncTail: " << tilingInfo_.ncInner << "/" << tilingInfo_.ncOuter << "/"
         << tilingInfo_.ncTail;
    info << ", hInner/hOuter/hTail: " << tilingInfo_.hInner << "/" << tilingInfo_.hOuter << "/"
         << tilingInfo_.hTail;
    info << ", wInner/wOuter/wTail: " << tilingInfo_.wInner << "/" << tilingInfo_.wOuter << "/"
         << tilingInfo_.wTail;
    info << ", totalBaseBlockNum: " << tilingInfo_.totalBaseBlockNum;
    info << ", normalCoreProcessNum: " << tilingInfo_.normalCoreProcessNum;
    info << ", usedCoreNum: " << tilingInfo_.usedCoreNum;
    info << ", tailCoreProcessNum: " << tilingInfo_.tailCoreProcessNum;
    info << ", blockOrder: NC_OUTER->H_OUTER->W_OUTER";
    info << ", searchStage: " << GetSearchStageName(tilingInfo_.searchStage);
    info << ", legacyBlockFactor: " << tilingInfo_.blockFactor;
    info << ", legacyBlockTail: " << tilingInfo_.blockTail;
    info << ", legacyCoreNums: " << tilingInfo_.coreNums;
    info << ", maxCount: " << tilingInfo_.maxCount;
    info << ", batchCount: " << tilingInfo_.batchCount;
    info << ", kernelMaxH/kernelMaxW: " << tilingInfo_.kernelMaxH << "/" << tilingInfo_.kernelMaxW;
    info << ", wAlignedBytes: " << tilingInfo_.wAlignedBytes;
    info << ", inputBufferBytes: " << tilingInfo_.inputBufferBytes;
    info << ", outputBufferBytes: " << tilingInfo_.outputBufferBytes;
    info << ", singleMetadataBufferBytes: " << tilingInfo_.singleMetadataBufferBytes;
    info << ", metadataBufferBytes: " << tilingInfo_.metadataBufferBytes;
    info << ", totalBufferBytes: " << tilingInfo_.totalBufferBytes;
    info << ", availableUbBytes: " << tilingInfo_.availableUbBytes;
    OP_LOGI("AdaptiveAvgPool2dBigKernelMultiCopy", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool2dBigKernelMultiCopyTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dBigKernelMultiCopyTiling DoOpTiling start.");
    OP_CHECK_IF(CheckOutputDtypeInfo() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2d big kernel multi copy output dtype unexpected"),
        return ge::GRAPH_FAILED);
    InitLegacyBlockTiling();
    InitStageOneRuleTile();
    DoUBTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dBigKernelMultiCopyTiling::PostTiling()
{
    context_->SetBlockDim(tilingInfo_.coreNums);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dBigKernelMultiCopyTiling, 1);

} // namespace optiling
