
/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
/*!
 * \file adaptive_avg_pool3d_grad_tiling_legacy.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_grad_tiling.h"
#include <algorithm>
#include <iostream>

namespace optiling {

namespace {
constexpr int64_t RESERVED_UB = 3L * 1024L;
constexpr int64_t INDEX_USE_UB = 3L * 1024L;
constexpr int64_t ALIGN_SIZE = 32;
constexpr int64_t BF_FP16_DSIZE = 2;
constexpr int64_t FP32_DSIZE = 4;

constexpr int64_t Y_GRAD_DIMS = 4;
constexpr int64_t X_DIMS_4 = 4;
constexpr int64_t X_DIMS_5 = 5;

constexpr int64_t FP32_DTYPE_KEY = 0;
constexpr int64_t FP16_DTYPE_KEY = 1;
constexpr int64_t BF16_DTYPE_KEY = 2;

constexpr int64_t NC_SMALL_KEY = 0;
constexpr int64_t NC_LARGE_KEY = 1;
constexpr int64_t DTYPE_KEY_WEIGHT = 10;

constexpr size_t DIM0 = 0;
constexpr size_t DIM1 = 1;
constexpr size_t DIM2 = 2;
constexpr size_t DIM3 = 3;
constexpr size_t DIM4 = 4;
}  // namespace

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::GetShapeAttrsInfo()
{
    OP_LOGD(context_->GetNodeName(), "Enter AdaptiveAvgPool3dGradTilingLegacy GetShapeAttrsInfo.");

    // legacy 1971 作为 fallback，不跑 ASCEND950
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();
    if (socVersion == platform_ascendc::SocVersion::ASCEND950) {
        return ge::GRAPH_PARAM_INVALID;
    }

    auto const yGradShape = context_->GetInputShape(0)->GetStorageShape();
    OP_CHECK_IF(yGradShape.GetDimNum() != Y_GRAD_DIMS,
                OP_LOGE(context_->GetNodeName(),
                        "Check yGrad shape failed, dim num of yGrad must be 4, actual is %zu.",
                        yGradShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    auto const xShapeVal = context_->GetInputShape(1)->GetStorageShape();
    OP_CHECK_IF((xShapeVal.GetDimNum() != X_DIMS_4 && xShapeVal.GetDimNum() != X_DIMS_5),
                OP_LOGE(context_->GetNodeName(),
                        "Check x shape failed, dim num of x must be 4 or 5, actual is %zu.",
                        xShapeVal.GetDimNum()),
                return ge::GRAPH_FAILED);

    auto const yGradDtype = context_->GetInputDesc(0)->GetDataType();
    OP_CHECK_IF(!GetDataTypeKey(yGradDtype),
                OP_LOGE(context_->GetNodeName(),
                        "The dtype of input must be in [float32, float16, bfloat16]."),
                return ge::GRAPH_FAILED);

    dOut_ = yGradShape.GetDim(DIM0);
    hOut_ = yGradShape.GetDim(DIM1);
    wOut_ = yGradShape.GetDim(DIM2);
    ncNum_ = yGradShape.GetDim(DIM3);

    if (xShapeVal.GetDimNum() == X_DIMS_4) {
        dIn_ = xShapeVal.GetDim(DIM1);
        hIn_ = xShapeVal.GetDim(DIM2);
        wIn_ = xShapeVal.GetDim(DIM3);
    } else {
        dIn_ = xShapeVal.GetDim(DIM2);
        hIn_ = xShapeVal.GetDim(DIM3);
        wIn_ = xShapeVal.GetDim(DIM4);
    }

    OP_CHECK_IF(dOut_ <= 0 || hOut_ <= 0 || wOut_ <= 0 || ncNum_ <= 0,
                OP_LOGE(context_->GetNodeName(), "Invalid yGrad shape value."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dIn_ <= 0 || hIn_ <= 0 || wIn_ <= 0,
                OP_LOGE(context_->GetNodeName(), "Invalid x shape value."),
                return ge::GRAPH_FAILED);

    ncAlign_ = Ops::Base::CeilDiv(ncNum_, dataAlign_) * dataAlign_;
    deterministicFlag_ = (context_->GetDeterministic() == 1) ? 1 : 0;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr =
            static_cast<const AdaptiveAvgPool3dGradCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null."),
                    return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = static_cast<int64_t>(compileInfoPtr->ubSizePlatForm);
        sysWorkspaceSize_ = static_cast<int64_t>(compileInfoPtr->sysWorkspaceSize);
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        sysWorkspaceSize_ = static_cast<int64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());

        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    }

    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize_ <= RESERVED_UB + INDEX_USE_UB,
                OP_LOGE(context_->GetNodeName(), "ubSize is too small, ubSize=%ld.", ubSize_),
                return ge::GRAPH_FAILED);

    if (deterministicFlag_ == 1) {
        coreNum_ = 1;
    }
    ubSize_ = ubSize_ - RESERVED_UB - INDEX_USE_UB;

    return ge::GRAPH_SUCCESS;
}

bool AdaptiveAvgPool3dGradTilingLegacy::IsCapable()
{
    return true;
}

void AdaptiveAvgPool3dGradTilingLegacy::CalTilingPolicy()
{
    int64_t alignNum = ALIGN_SIZE / yGradDSize_;

    if (dIn_ % dOut_ == 0 && hIn_ % hOut_ == 0 && wIn_ % wOut_ == 0) {
        isAtomicAdd_ = 0;
    }

    if (isAtomicAdd_ == 1 && yGradDSize_ == BF_FP16_DSIZE) {
        useWorkspaceSize_ = ncNum_ * dIn_ * hIn_ * wIn_ * FP32_DSIZE;
    } else {
        useWorkspaceSize_ = 0;
    }

    if (yGradDSize_ == BF_FP16_DSIZE) {
        perCalcSize_ = ncAlign_ * yGradDSize_ +
                       ncAlign_ * FP32_DSIZE +
                       ncAlign_ * yGradDSize_ +
                       ncAlign_ * FP32_DSIZE;
    } else {
        perCalcSize_ = ncAlign_ * yGradDSize_ +
                       ncAlign_ * yGradDSize_;
    }

    if (perCalcSize_ < ubSize_) {
        taskNum_ = dOut_ * hOut_ * wOut_;
        yNumPerCalc_ = ubSize_ / perCalcSize_;
        tilingKey_ = tilingKey_ * DTYPE_KEY_WEIGHT + NC_SMALL_KEY;
        ncAlignSliceLength_ = ncAlign_;
        ncAlignSliceTail_ = ncAlign_;
        ncSliceNum_ = 1;
    } else {
        tilingKey_ = tilingKey_ * DTYPE_KEY_WEIGHT + NC_LARGE_KEY;

        int64_t estimatedSliceNum = Ops::Base::CeilDiv(perCalcSize_, ubSize_);
        int64_t rawSliceLength = ncAlign_ / estimatedSliceNum;
        ncAlignSliceLength_ = (rawSliceLength / alignNum) * alignNum;
        ncAlignSliceLength_ = std::max<int64_t>(alignNum, ncAlignSliceLength_);
        ncAlignSliceLength_ = std::min<int64_t>(ncAlignSliceLength_, ncAlign_);

        ncSliceNum_ = Ops::Base::CeilDiv(ncNum_, ncAlignSliceLength_);
        ncAlignSliceTail_ = ncNum_ - ncAlignSliceLength_ * (ncSliceNum_ - 1);
        taskNum_ = dOut_ * hOut_ * wOut_ * ncSliceNum_;
        yNumPerCalc_ = 1;
    }

    taskCoreUsed_ = std::min<int64_t>(taskNum_, static_cast<int64_t>(coreNum_));
    taskNumPerCore_ = Ops::Base::CeilDiv(taskNum_, taskCoreUsed_);
    taskCoreUsed_ = Ops::Base::CeilDiv(taskNum_, taskNumPerCore_);
    taskNumLastCore_ = taskNum_ - taskNumPerCore_ * (taskCoreUsed_ - 1);
    yNumPerCalc_ = std::min<int64_t>(yNumPerCalc_, taskNumPerCore_);

    context_->SetTilingKey(static_cast<uint64_t>(tilingKey_));
}

void AdaptiveAvgPool3dGradTilingLegacy::SetBaseTilingData()
{
    tilingData_.set_ncNum(ncNum_);
    tilingData_.set_dIn(dIn_);
    tilingData_.set_hIn(hIn_);
    tilingData_.set_wIn(wIn_);
    tilingData_.set_dOut(dOut_);
    tilingData_.set_hOut(hOut_);
    tilingData_.set_wOut(wOut_);
    tilingData_.set_taskCoreUsed(taskCoreUsed_);
    tilingData_.set_taskNumPerCore(taskNumPerCore_);
    tilingData_.set_taskNumLastCore(taskNumLastCore_);
    tilingData_.set_yNumPerCalc(yNumPerCalc_);
    tilingData_.set_ncSliceNum(ncSliceNum_);
    tilingData_.set_ncAlignSliceLength(ncAlignSliceLength_);
    tilingData_.set_ncAlignSliceTail(ncAlignSliceTail_);
    tilingData_.set_isAtomicAdd(isAtomicAdd_);
    tilingData_.set_deterministicFlag(deterministicFlag_);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::DoOpTiling()
{
    CalTilingPolicy();
    SetBaseTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);

    // 这里修掉 1971 原来重复 +sysWorkspace 的问题
    workspaces[0] = static_cast<size_t>(useWorkspaceSize_) +
                    static_cast<size_t>(sysWorkspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingLegacy::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(taskCoreUsed_));
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                             context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingLegacy::GetTilingKey() const
{
    return static_cast<uint64_t>(tilingKey_);
}

bool AdaptiveAvgPool3dGradTilingLegacy::GetDataTypeKey(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            yGradDSize_ = BF_FP16_DSIZE;
            tilingKey_ = FP16_DTYPE_KEY;
            dataAlign_ = blockBytes_ / yGradDSize_;
            break;
        case ge::DT_BF16:
            yGradDSize_ = BF_FP16_DSIZE;
            tilingKey_ = BF16_DTYPE_KEY;
            dataAlign_ = blockBytes_ / yGradDSize_;
            break;
        case ge::DT_FLOAT:
            yGradDSize_ = FP32_DSIZE;
            tilingKey_ = FP32_DTYPE_KEY;
            dataAlign_ = blockBytes_ / yGradDSize_;
            break;
        default:
            return false;
    }
    return true;
}

void AdaptiveAvgPool3dGradTilingLegacy::PrintTilingData() const
{
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] ncNum=%ld", ncNum_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] dIn=%ld hIn=%ld wIn=%ld", dIn_, hIn_, wIn_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] dOut=%ld hOut=%ld wOut=%ld", dOut_, hOut_, wOut_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] taskCoreUsed=%ld", taskCoreUsed_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] taskNumPerCore=%ld", taskNumPerCore_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] taskNumLastCore=%ld", taskNumLastCore_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] yNumPerCalc=%ld", yNumPerCalc_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] ncSliceNum=%ld", ncSliceNum_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] ncAlignSliceLength=%ld", ncAlignSliceLength_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] ncAlignSliceTail=%ld", ncAlignSliceTail_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] isAtomicAdd=%ld", isAtomicAdd_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] deterministicFlag=%ld", deterministicFlag_);
    OP_LOGD(context_->GetNodeName(), "[Legacy1971] tilingKey=%ld", tilingKey_);
}

REGISTER_TILING_TEMPLATE("AdaptiveAvgPool3dGrad", AdaptiveAvgPool3dGradTilingLegacy, 12);

}  // namespace optiling