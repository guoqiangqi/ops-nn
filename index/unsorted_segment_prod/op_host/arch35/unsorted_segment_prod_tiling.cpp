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
 * \file unsorted_segment_prod_tiling.cpp
 * \brief unsorted_segment_prod_tiling
 */

#include "unsorted_segment_prod_tiling.h"
#include "index/unsorted_segment_common/op_kernel/arch35/unsorted_segment_prod_tiling_key.h"

using Ops::NN::Optiling::TilingRegistry;
using namespace AscendC;
using namespace UnsortedSegmentProd;

namespace optiling {

static ge::graphStatus Tiling4UnsortedSegmentProd(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling for UnsortedSegmentProd is running");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4UnsortedSegmentProd(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentProd enter.");

    auto compileInfo = context->GetCompiledInfo<UnsortedSegmentCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->maxThread = Ops::Base::GetSimtMaxThreadNum(context);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;

    OP_CHECK_IF((compileInfo->coreNum <= 0), OP_LOGE(context, "Failed to get corenum size"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "corenum_platform is %lu", compileInfo->coreNum);

    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "Failed to get ub size"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform is %lu", compileInfo->ubSizePlatForm);

    OP_CHECK_IF((compileInfo->maxThread <= 0), OP_LOGE(context, "Failed to get max_thread"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "max_thread_platform is %lu", compileInfo->maxThread);
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentProd end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UnsortedSegmentProd)
    .Tiling(Tiling4UnsortedSegmentProd)
    .TilingParse<UnsortedSegmentCompileInfo>(TilingPrepare4UnsortedSegmentProd);

ge::graphStatus UnsortedSegmentProdSimtTiling::DoOpTiling()
{
    uint64_t inputLength = dataShapeSize_;
    uint64_t outSize = outputOuterDim_ * innerDim_;
    constexpr uint64_t WARP = 32;
    constexpr uint64_t PROD_UB_MIN_FACTOR = 256;

    uint64_t curEff = Ops::Base::CeilDiv(inputLength, static_cast<uint64_t>(maxThread_));
    if (curEff < totalCoreNum_ / 2) {
        uint64_t dynMaxThread = Ops::Base::CeilDiv(inputLength, totalCoreNum_);
        dynMaxThread = Ops::Base::CeilAlign(dynMaxThread, WARP);
        dynMaxThread = std::max(dynMaxThread, WARP);
        dynMaxThread = std::min(dynMaxThread, static_cast<uint64_t>(maxThread_));
        maxThread_ = static_cast<uint32_t>(dynMaxThread);
    }
    usedCoreNum_ = Ops::Base::CeilDiv(inputLength, static_cast<uint64_t>(maxThread_));
    usedCoreNum_ = std::min(usedCoreNum_, totalCoreNum_);
    uint64_t normBlockData = Ops::Base::CeilDiv(outSize, totalCoreNum_);
    normBlockData = std::max(normBlockData, PROD_UB_MIN_FACTOR / dataTypeBytes_);
    uint64_t initUsedCore = Ops::Base::CeilDiv(outSize, normBlockData);
    usedCoreNum_ = std::max(usedCoreNum_, initUsedCore);
    usedCoreNum_ = std::min(usedCoreNum_, totalCoreNum_);
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

bool UnsortedSegmentProdSimdSplitColTiling::IsCapable()
{
    constexpr uint64_t LAST_DIM_SIMD_COND = 0;
    constexpr uint64_t BUFFER_NUM = 2;
    constexpr uint64_t PROD_BASE_A_SIZE = 224;
    constexpr uint64_t RATIO_BY_SORT = 500;
    constexpr uint64_t MIN_SPLIT_CORES = 4;
    if (innerDim_ * dataTypeBytes_ > totalCoreNum_ * LAST_DIM_SIMD_COND && ratio_ < RATIO_BY_SORT) {
        normBlockData_ = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                              ubBlockSize_ / dataTypeBytes_);
        normBlockData_ = std::max(normBlockData_, LAST_DIM_SIMD_COND / dataTypeBytes_);
        usedCoreNum_ = Ops::Base::CeilDiv(innerDim_, normBlockData_);
        if (usedCoreNum_ < MIN_SPLIT_CORES && ratio_ > 100) {
            return false;
        }
        tailBlockData_ = innerDim_ - (usedCoreNum_ - 1UL) * normBlockData_;
        baseA_ = std::min(PROD_BASE_A_SIZE / dataTypeBytes_, normBlockData_);
        baseS_ = 1UL;
        outUbsize_ = outputOuterDim_ * baseA_ * dataTypeBytes_;
        uint64_t needUbSize = outUbsize_ + baseS_ * baseA_ * dataTypeBytes_ * BUFFER_NUM +
                              (baseS_ * idTypeBytes_ + ubBlockSize_) * BUFFER_NUM;
        return needUbSize < ubSize_;
    }
    return false;
}

bool UnsortedSegmentProdSortSimtTiling::IsCapable()
{
    constexpr uint32_t INNER_DIM_ELEM_THRESHOLD = 32;
    constexpr uint32_t IN_OUT_RATE_THRESHOLD = 5;
    if (inputOuterDim_ / outputOuterDim_ >= IN_OUT_RATE_THRESHOLD && innerDim_ < INNER_DIM_ELEM_THRESHOLD) {
        return true;
    }
    return false;
}

bool UnsortedSegmentProdOutFlTiling::IsCapable()
{
    if (!UnsortedSegmentOutFlTiling::IsCapable()) {
        return false;
    }
    if (dataShapeSize_ == 0UL) {
        return true;
    }
    constexpr uint64_t OUTFL_ECONOMIC_FACTOR = 2;
    uint64_t outputSize = outputOuterDim_ * innerDim_;
    return inputOuterDim_ > outputSize * totalCoreNum_ * OUTFL_ECONOMIC_FACTOR;
}

namespace {
constexpr uint64_t OFW_SYS_WORKSPACE = 16UL * 1024 * 1024;
constexpr uint64_t OFW_WORKSPACE_LIMIT = 64UL * 1024 * 1024;
constexpr uint64_t OFW_MERGE_CHUNK_HOST = 4096;
constexpr uint64_t OFW_MIN_OUT_SIZE = 128;
constexpr uint64_t OFW_OUTFL_ECONOMIC_FACTOR = 2;
constexpr uint64_t OFW_ROW_NUM = 16;
} // namespace

bool UnsortedSegmentProdOutFlWsMergeTiling::IsCapable()
{
    if (!UnsortedSegmentOutFlTiling::IsCapable()) {
        return false;
    }
    if (dataShapeSize_ == 0UL || inputOuterDim_ == 0UL) {
        return false;
    }
    uint64_t outputSize = outputOuterDim_ * innerDim_;
    if (inputOuterDim_ <= outputSize * totalCoreNum_ * OFW_OUTFL_ECONOMIC_FACTOR) {
        return false;
    }
    if (outputSize < OFW_MIN_OUT_SIZE) {
        return false;
    }
    uint64_t tmpBytes = Ops::Base::CeilAlign(outputSize * dataTypeBytes_, ubBlockSize_) * OFW_ROW_NUM;
    uint64_t xBytes = (OFW_ROW_NUM * innerDim_ * dataTypeBytes_ + ubBlockSize_) * 2UL;
    uint64_t idxBytes = (OFW_ROW_NUM * idTypeBytes_ + ubBlockSize_) * 2UL;
    uint64_t mergeBytes = 3UL * OFW_MERGE_CHUNK_HOST * dataTypeBytes_;
    if (xBytes + idxBytes + tmpBytes + mergeBytes >= ubSize_) {
        return false;
    }
    uint64_t wsStrideElems = Ops::Base::CeilAlign(outputSize * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    if (totalCoreNum_ * wsStrideElems * dataTypeBytes_ > OFW_WORKSPACE_LIMIT) {
        return false;
    }
    return true;
}

ge::graphStatus UnsortedSegmentProdOutFlWsMergeTiling::UbAddBranchFixedP()
{
    constexpr uint64_t BUFFER_ADD_NUM = 2;

    maxIndexNum_ = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    if (1UL == maxIndexNum_) {
        usedCoreNum_ = std::min(inputOuterDim_, totalCoreNum_);
    } else {
        usedCoreNum_ = std::min(Ops::Base::CeilDiv(inputOuterDim_, maxIndexNum_), totalCoreNum_);
    }

    uint64_t outSize = outputOuterDim_ * innerDim_;
    uint64_t oneRowOutNumAlignBytes = Ops::Base::CeilAlign(outSize * dataTypeBytes_, ubBlockSize_);
    oneRowOutNumAlign_ = oneRowOutNumAlignBytes / dataTypeBytes_;
    accStride_ = oneRowOutNumAlign_;
    parallelNum_ = OFW_ROW_NUM;

    uint64_t tmpBufSize = oneRowOutNumAlignBytes * parallelNum_;
    uint64_t remainUbSize = (ubSize_ > tmpBufSize) ? (ubSize_ - tmpBufSize) / BUFFER_ADD_NUM : 0UL;
    uint64_t rowUb = 0UL;
    if (remainUbSize > ubBlockSize_ * 2UL) {
        rowUb = (remainUbSize - ubBlockSize_ * 2UL) / (innerDim_ * dataTypeBytes_ + idTypeBytes_);
    }
    if (rowUb > maxIndexNum_) {
        rowUb = maxIndexNum_;
    }
    if (rowUb == 0UL) {
        rowUb = 1UL;
    }
    rowNumUb_ = rowUb;
    oneCoreUbLoopTimes_ = (maxIndexNum_ + rowNumUb_ - 1UL) / rowNumUb_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentProdOutFlWsMergeTiling::DoOpTiling()
{
    UbAddBranchFixedP();
    UnsortedSegmentOutFlTiling::SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t UnsortedSegmentProdOutFlWsMergeTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_OUT_FL_WS_MERGE, USS_CAST_NONE);
    return tilingKey;
}

ge::graphStatus UnsortedSegmentProdOutFlWsMergeTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    uint64_t outSize = outputOuterDim_ * innerDim_;
    wsStride_ = Ops::Base::CeilAlign(outSize * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    workspaces[0] = OFW_SYS_WORKSPACE + usedCoreNum_ * wsStride_ * dataTypeBytes_;
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdOutFlWsMergeTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", usedCoreNum: " << usedCoreNum_;
    info << ", inputOuterDim: " << inputOuterDim_;
    info << ", outputOuterDim: " << outputOuterDim_;
    info << ", innerDim: " << innerDim_;
    info << ", maxIndexNum: " << maxIndexNum_;
    info << ", oneCoreUbLoopTimes: " << oneCoreUbLoopTimes_;
    info << ", rowNumUb: " << rowNumUb_;
    info << ", parallelNum(fixed): " << parallelNum_;
    info << ", wsStride: " << wsStride_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

namespace {
constexpr uint64_t IP_MIN_CORE_GAIN = 4;
constexpr uint64_t IP_WIDE_CORE_GAIN = 16;
constexpr uint64_t IP_MIN_INPUT_ROWS = 1024;
constexpr uint64_t IP_MERGE_CHUNK_MAX = 4096;
constexpr uint64_t IP_UB_RESERVE = 8 * 1024;
constexpr uint64_t IP_SYS_WORKSPACE = 16UL * 1024 * 1024;
constexpr uint64_t IP_WORKSPACE_LIMIT = 64UL * 1024 * 1024;
} // namespace

bool UnsortedSegmentProdInputPartTiling::IsCapable()
{
    if (dataType_ == ge::DT_INT64 || dataType_ == ge::DT_UINT64) {
        return false;
    }
    if (dataShapeSize_ == 0UL || innerDim_ == 0UL || outputOuterDim_ == 0UL || inputOuterDim_ == 0UL) {
        return false;
    }
    uint64_t colNormBlock = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                                 ubBlockSize_ / dataTypeBytes_);
    uint64_t colUsedCore = Ops::Base::CeilDiv(innerDim_, colNormBlock);
    if (colUsedCore >= IP_WIDE_CORE_GAIN) {
        return false;
    }
    if (inputOuterDim_ < IP_MIN_INPUT_ROWS) {
        return false;
    }
    innerAlign_ = Ops::Base::CeilAlign(innerDim_ * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    ySize_ = outputOuterDim_ * innerAlign_;
    uint64_t yBytes = ySize_ * dataTypeBytes_;
    uint64_t xBytes = innerAlign_ * dataTypeBytes_ * 2UL;
    uint64_t idsBytes = (idTypeBytes_ + ubBlockSize_) * 2UL;
    uint64_t mergeBytes = IP_MERGE_CHUNK_MAX * dataTypeBytes_ * 2UL;
    if (yBytes + xBytes + idsBytes + mergeBytes + IP_UB_RESERVE >= ubSize_) {
        return false;
    }
    uint64_t rows = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    uint64_t partCore = Ops::Base::CeilDiv(inputOuterDim_, rows);
    partCore = std::min(partCore, totalCoreNum_);
    if (partCore <= colUsedCore) {
        return false;
    }
    if (partCore * yBytes > IP_WORKSPACE_LIMIT) {
        return false;
    }
    return true;
}

ge::graphStatus UnsortedSegmentProdInputPartTiling::DoOpTiling()
{
    innerAlign_ = Ops::Base::CeilAlign(innerDim_ * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    ySize_ = outputOuterDim_ * innerAlign_;

    normRowNum_ = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    partCoreNum_ = Ops::Base::CeilDiv(inputOuterDim_, normRowNum_);
    partCoreNum_ = std::min(partCoreNum_, totalCoreNum_);

    uint64_t yBytes = ySize_ * dataTypeBytes_;
    uint64_t mergeBytes = IP_MERGE_CHUNK_MAX * dataTypeBytes_ * 2UL;
    uint64_t avail = (ubSize_ > yBytes + mergeBytes + IP_UB_RESERVE) ? (ubSize_ - yBytes - mergeBytes - IP_UB_RESERVE) :
                                                                       0UL;
    uint64_t perRow = innerAlign_ * dataTypeBytes_ * 2UL + idTypeBytes_ * 2UL;
    baseS_ = (perRow > 0UL) ? (avail / perRow) : 1UL;
    baseS_ = std::max(baseS_, static_cast<uint64_t>(1));
    baseS_ = std::min(baseS_, normRowNum_);

    uint64_t rowsPerCore = Ops::Base::CeilDiv(outputOuterDim_, totalCoreNum_);
    mergeNormNum_ = rowsPerCore * innerAlign_;
    uint64_t chunkRows = (innerAlign_ > 0UL) ? (IP_MERGE_CHUNK_MAX / innerAlign_) : 1UL;
    chunkRows = std::max(chunkRows, static_cast<uint64_t>(1));
    chunkRows = std::min(chunkRows, rowsPerCore);
    mergeChunk_ = chunkRows * innerAlign_;

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdInputPartTiling::SetTilingData()
{
    UnsortedSegment::UnsortedSegmentProdInputPartTilingData*
        tilingData = context_->GetTilingData<UnsortedSegment::UnsortedSegmentProdInputPartTilingData>();
    tilingData->inputOuterDim = inputOuterDim_;
    tilingData->outputOuterDim = outputOuterDim_;
    tilingData->innerDim = innerDim_;
    tilingData->normRowNum = normRowNum_;
    tilingData->baseS = baseS_;
    tilingData->partCoreNum = partCoreNum_;
    tilingData->mergeNormNum = mergeNormNum_;
    tilingData->mergeChunk = mergeChunk_;
}

uint64_t UnsortedSegmentProdInputPartTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_INPUT_PART, USS_CAST_NONE);
    return tilingKey;
}

ge::graphStatus UnsortedSegmentProdInputPartTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    uint64_t usrSize = partCoreNum_ * ySize_ * dataTypeBytes_;
    workspaces[0] = IP_SYS_WORKSPACE + usrSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentProdInputPartTiling::PostTiling()
{
    context_->SetBlockDim(totalCoreNum_);
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdInputPartTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", inputOuterDim: " << inputOuterDim_;
    info << ", outputOuterDim: " << outputOuterDim_;
    info << ", innerDim: " << innerDim_;
    info << ", innerAlign: " << innerAlign_;
    info << ", normRowNum: " << normRowNum_;
    info << ", baseS: " << baseS_;
    info << ", partCoreNum: " << partCoreNum_;
    info << ", mergeNormNum: " << mergeNormNum_;
    info << ", mergeChunk: " << mergeChunk_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

namespace {
constexpr uint64_t SS_SYS_WORKSPACE = 16UL * 1024UL * 1024UL;
constexpr uint64_t SS_SORT_TILE = 8192UL;
constexpr uint64_t SS_INNER_MIN = 128UL;
constexpr uint64_t SS_INNER_MAX = 512UL;
constexpr uint64_t SS_MIN_INPUT_ROWS = 1024UL;
} // namespace

bool UnsortedSegmentProdSegmentSortTiling::IsCapable()
{
    if (dataTypeBytes_ != 4UL) {
        return false;
    }
    if (dataShapeSize_ == 0UL || innerDim_ == 0UL || outputOuterDim_ == 0UL || inputOuterDim_ == 0UL) {
        return false;
    }
    if (innerDim_ < SS_INNER_MIN || innerDim_ >= SS_INNER_MAX) {
        return false;
    }
    if (inputOuterDim_ < SS_MIN_INPUT_ROWS) {
        return false;
    }
    uint64_t normBlock = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                              ubBlockSize_ / dataTypeBytes_);
    if (normBlock != ubBlockSize_ / dataTypeBytes_) {
        return false;
    }
    constexpr uint64_t INT32_MAX_BOUND = 2147483647UL;
    if (outputOuterDim_ > INT32_MAX_BOUND) {
        return false;
    }
    return true;
}

ge::graphStatus UnsortedSegmentProdSegmentSortTiling::DoOpTiling()
{
    uint64_t rowNum = inputOuterDim_;
    uint64_t blockNum = (rowNum == 0UL) ? 1UL : (rowNum < totalCoreNum_ ? rowNum : totalCoreNum_);
    uint64_t perCoreRows = (blockNum == 0UL) ? 0UL : Ops::Base::CeilDiv(rowNum, blockNum);
    blockNum = (perCoreRows == 0UL) ? 1UL : Ops::Base::CeilDiv(rowNum, perCoreRows);
    uint64_t tailCoreRows = rowNum - (blockNum - 1UL) * perCoreRows;

    blockNum_ = blockNum;
    blockTilingSize_ = perCoreRows * innerDim_;
    tailBlockTilingSize_ = tailCoreRows * innerDim_;
    usedCoreNum_ = blockNum;

    padM_ = rowNum;
    if (rowNum > SS_SORT_TILE) {
        uint64_t runCnt = 1UL;
        while (runCnt * 2UL <= blockNum) {
            runCnt *= 2UL;
        }
        while (Ops::Base::CeilDiv(rowNum, runCnt) > SS_SORT_TILE) {
            runCnt *= 2UL;
        }
        padM_ = runCnt * Ops::Base::CeilDiv(rowNum, runCnt);
    }

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdSegmentSortTiling::SetTilingData()
{
    UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData*
        tilingData = context_->GetTilingData<UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData>();
    tilingData->blockNum = blockNum_;
    tilingData->blockTilingSize = blockTilingSize_;
    tilingData->tailBlockTilingSize = tailBlockTilingSize_;
    tilingData->innerDim = innerDim_;
    tilingData->outputOuterDim = outputOuterDim_;
}

uint64_t UnsortedSegmentProdSegmentSortTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_SEGMENT_SORT, USS_CAST_NONE);
    return tilingKey;
}

ge::graphStatus UnsortedSegmentProdSegmentSortTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    uint64_t sliceAlign = Ops::Base::CeilAlign(innerDim_, static_cast<uint64_t>(8));
    uint64_t mAlign = Ops::Base::CeilAlign(padM_, static_cast<uint64_t>(8)) + 128UL;
    workspaces[0] = SS_SYS_WORKSPACE + mAlign * 4UL * 4UL + blockNum_ * sliceAlign * 4UL;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentProdSegmentSortTiling::PostTiling()
{
    context_->SetBlockDim(blockNum_);
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdSegmentSortTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", blockNum: " << blockNum_;
    info << ", blockTilingSize: " << blockTilingSize_;
    info << ", tailBlockTilingSize: " << tailBlockTilingSize_;
    info << ", innerDim: " << innerDim_;
    info << ", outputOuterDim: " << outputOuterDim_;
    info << ", inputOuterDim: " << inputOuterDim_;
    info << ", padM: " << padM_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdOutFlWsMergeTiling, 8);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdOutFlTiling, 10);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdInputPartTiling, 15);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSegmentSortTiling, 17);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSimtTiling, 100);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSimdSplitColTiling, 20);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSortSimtTiling, 60);

} // namespace optiling
