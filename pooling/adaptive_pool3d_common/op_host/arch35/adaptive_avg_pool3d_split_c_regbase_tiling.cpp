/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_split_c_regbase_tiling.cpp
 * \brief Tiling for AdaptiveAvgPool3d split_c regbase template (NCDHW, regbase).
 *        Mirrors AdaptiveAvgPool3dParaPoolTiling; IsCapable selects when C is large
 *        (NC >= vfLen) and kernel size is within limit. GetTilingKey returns TPL_MODE_3.
 */

#include <sstream>
#include <algorithm>
#include "adaptive_avg_pool3d_split_c_regbase_tiling.h"

namespace optiling {

static constexpr uint64_t SC_RB_KERNEL_SIZE_LIMIT = 350;
static constexpr uint64_t SC_RB_RESERVE_UB = 0;
static constexpr uint64_t SC_RB_MAX_UB_BUF_NUM = 2;
static constexpr uint64_t SC_RB_TRANS_ADDR_LEN = 16;
static constexpr uint64_t SC_RB_DOUBLE = 2;

// ---- UB size helpers (mirrors para tiling) -----------------------------------

void AdaptiveAvgPool3dSplitCRegbaseTiling::CalMaxUbSplitSize()
{
    auto doNum      = computeInfo_.doFactor;
    auto hoNum      = computeInfo_.hoFactor;
    auto woNum      = computeInfo_.woFactor;
    auto woNumAlign = Ops::Base::CeilAlign(woNum, computeInfo_.alignNum);

    auto wiDataLen      = computeInfo_.woFactor * computeInfo_.kernelWMax;
    auto hiDataLen      = computeInfo_.hoFactor * computeInfo_.kernelHMax;
    auto diDataLen      = computeInfo_.doFactor * computeInfo_.kernelDMax;
    auto wiDataLenAlign = Ops::Base::CeilAlign(wiDataLen, computeInfo_.alignNum);

    auto maxD   = std::max(doNum, diDataLen);
    auto maxH   = std::max(hoNum, hiDataLen);
    auto maxW   = std::max(woNumAlign, wiDataLenAlign);
    auto maxDhw = Ops::Base::CeilAlign(maxD * maxH * maxW, SC_RB_TRANS_ADDR_LEN);

    computeInfo_.maxInputSize = maxDhw * computeInfo_.ncFactor;
    computeInfo_.maxDimOut    = std::max({doNum, hoNum, woNum});
}

uint64_t AdaptiveAvgPool3dSplitCRegbaseTiling::CalOccupySize()
{
    CalMaxUbSplitSize();
    uint64_t dataBlock  = Ops::Base::GetUbBlockSize(context_);
    auto xDtypeSize     = static_cast<uint64_t>(ge::GetSizeByDataType(input_.xDtype));
    auto occupySize =
        computeInfo_.maxInputSize * xDtypeSize +
        computeInfo_.maxInputSize * ge::GetSizeByDataType(ge::DT_FLOAT) * SC_RB_MAX_UB_BUF_NUM +
        Ops::Base::CeilAlign(computeInfo_.maxDimOut  * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
        Ops::Base::CeilAlign(computeInfo_.doFactor   * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
        Ops::Base::CeilAlign(computeInfo_.hoFactor   * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
        Ops::Base::CeilAlign(computeInfo_.woFactor   * ge::GetSizeByDataType(ge::DT_INT32), dataBlock);
    return occupySize;
}

void AdaptiveAvgPool3dSplitCRegbaseTiling::CalUbBlockFactor()
{
    computeInfo_.doOuter   = Ops::Base::CeilDiv(input_.dOut, computeInfo_.doFactor);
    computeInfo_.doTail    = input_.dOut - (computeInfo_.doOuter - 1) * computeInfo_.doFactor;
    computeInfo_.hoOuter   = Ops::Base::CeilDiv(input_.hOut, computeInfo_.hoFactor);
    computeInfo_.hoTail    = input_.hOut - (computeInfo_.hoOuter - 1) * computeInfo_.hoFactor;
    computeInfo_.woOuter   = Ops::Base::CeilDiv(input_.wOut, computeInfo_.woFactor);
    computeInfo_.woTail    = input_.wOut - (computeInfo_.woOuter - 1) * computeInfo_.woFactor;
    computeInfo_.ncOuter   = Ops::Base::CeilDiv(input_.nIn * input_.cIn, computeInfo_.ncFactor);
    computeInfo_.ncTail    = input_.nIn * input_.cIn - (computeInfo_.ncOuter - 1) * computeInfo_.ncFactor;

    computeInfo_.totalOuter  =
        computeInfo_.ncOuter * computeInfo_.woOuter * computeInfo_.hoOuter * computeInfo_.doOuter;
    computeInfo_.blockFactor = Ops::Base::CeilDiv(computeInfo_.totalOuter, input_.coreNum);
    computeInfo_.useCoreNum  = Ops::Base::CeilDiv(computeInfo_.totalOuter, computeInfo_.blockFactor);
    computeInfo_.blockTail   =
        computeInfo_.totalOuter - (computeInfo_.useCoreNum - 1) * computeInfo_.blockFactor;
}

void AdaptiveAvgPool3dSplitCRegbaseTiling::BinarySearch(uint64_t& initFactor)
{
    if (initFactor <= 1) {
        return;
    }
    uint64_t left = 1, bestSplit = 1, right = initFactor;
    while (left <= right) {
        uint64_t mid = left + (right - left) / SC_RB_DOUBLE;
        initFactor = mid;
        if (CalOccupySize() < computeInfo_.availableUbSize && initFactor > 1) {
            bestSplit = mid;
            left      = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    initFactor = bestSplit;
}

void AdaptiveAvgPool3dSplitCRegbaseTiling::SearchOuterSingle(uint64_t& initFactor)
{
    if (initFactor <= 1) {
        return;
    }
    do {
        uint64_t lastBlockFactor = computeInfo_.blockFactor;
        initFactor -= 1;
        CalUbBlockFactor();
        if (computeInfo_.blockFactor > lastBlockFactor) {
            initFactor += 1;
            break;
        }
    } while (computeInfo_.useCoreNum < input_.coreNum && initFactor > 1);
}

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::SearchUbFactor()
{
    if (CalOccupySize() < computeInfo_.availableUbSize) {
        return ge::GRAPH_SUCCESS;
    }
    BinarySearch(computeInfo_.doFactor);
    if (CalOccupySize() < computeInfo_.availableUbSize) {
        return ge::GRAPH_SUCCESS;
    }
    BinarySearch(computeInfo_.hoFactor);
    if (CalOccupySize() < computeInfo_.availableUbSize) {
        return ge::GRAPH_SUCCESS;
    }
    BinarySearch(computeInfo_.woFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::SearchOuter()
{
    if (computeInfo_.useCoreNum == input_.coreNum) {
        return ge::GRAPH_SUCCESS;
    }
    SearchOuterSingle(computeInfo_.doFactor);
    if (computeInfo_.useCoreNum == input_.coreNum) {
        return ge::GRAPH_SUCCESS;
    }
    SearchOuterSingle(computeInfo_.hoFactor);
    if (computeInfo_.useCoreNum == input_.coreNum) {
        return ge::GRAPH_SUCCESS;
    }
    SearchOuterSingle(computeInfo_.woFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::InitUbFactor()
{
    auto kD = computeInfo_.kernelDMax;
    auto kH = computeInfo_.kernelHMax;
    auto kW = computeInfo_.kernelWMax;
    if (kW <= 0 || kH <= 0 || kD <= 0) {
        return ge::GRAPH_FAILED;
    }
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.woFactor = input_.wOut;
    computeInfo_.hoFactor = input_.hOut;
    computeInfo_.doFactor = input_.dOut;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::DoTilingForUbFactor()
{
    OP_CHECK_IF(
        InitUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "SplitCRegbase InitUbFactor failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        SearchUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "SplitCRegbase SearchUbFactor failed"),
        return ge::GRAPH_FAILED);
    CalUbBlockFactor();
    OP_CHECK_IF(
        SearchOuter() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "SplitCRegbase SearchOuter failed"),
        return ge::GRAPH_FAILED);
    CalUbBlockFactor();
    CalMaxUbSplitSize();
    return ge::GRAPH_SUCCESS;
}

// ---- IsCapable ---------------------------------------------------------------

bool AdaptiveAvgPool3dSplitCRegbaseTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);

    // split_c regbase handles NCDHW format
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(),
                "AdaptiveAvgPool3dSplitCRegbaseTiling: not NCDHW format, skip.");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    computeInfo_.vfLen          = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    computeInfo_.alignNum       = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    computeInfo_.availableUbSize = input_.ubSize - SC_RB_RESERVE_UB;
    computeInfo_.ncFactor       = computeInfo_.vfLen;
    computeInfo_.woFactor       = 1;
    computeInfo_.hoFactor       = 1;
    computeInfo_.doFactor       = 1;

    computeInfo_.kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    computeInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    computeInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    bool isKernelSizeMeet = (computeInfo_.kernelDMax * computeInfo_.kernelHMax * computeInfo_.kernelWMax
                              < SC_RB_KERNEL_SIZE_LIMIT);
    // split_c: C dimension should be large (NC >= vfLen)
    bool isNcLenEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / SC_RB_DOUBLE);
    bool isUbEnough    = (CalOccupySize() <= computeInfo_.availableUbSize);

    bool isCapable = isKernelSizeMeet && isNcLenEnough && isUbEnough;
    OP_LOGD(context_->GetNodeName(),
            "AdaptiveAvgPool3dSplitCRegbaseTiling IsCapable: %s, NC=%lu, kernelDHW=%lu",
            isCapable ? "true" : "false",
            input_.nIn * input_.cIn,
            computeInfo_.kernelDMax * computeInfo_.kernelHMax * computeInfo_.kernelWMax);
    return isCapable;
}

// ---- SetTilingData / PrintTilingData -----------------------------------------

void AdaptiveAvgPool3dSplitCRegbaseTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitCRegbaseTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitCRegbaseTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
                OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn          = static_cast<int64_t>(input_.dIn);
    tilingData->hIn          = static_cast<int64_t>(input_.hIn);
    tilingData->wIn          = static_cast<int64_t>(input_.wIn);
    tilingData->dOut         = static_cast<int64_t>(input_.dOut);
    tilingData->hOut         = static_cast<int64_t>(input_.hOut);
    tilingData->wOut         = static_cast<int64_t>(input_.wOut);
    tilingData->useCoreNum   = static_cast<int64_t>(computeInfo_.useCoreNum);
    tilingData->blockFactor  = static_cast<int64_t>(computeInfo_.blockFactor);
    tilingData->blockTail    = static_cast<int64_t>(computeInfo_.blockTail);
    tilingData->ncFactor     = static_cast<int64_t>(computeInfo_.ncFactor);
    tilingData->doFactor     = static_cast<int64_t>(computeInfo_.doFactor);
    tilingData->hoFactor     = static_cast<int64_t>(computeInfo_.hoFactor);
    tilingData->woFactor     = static_cast<int64_t>(computeInfo_.woFactor);
    tilingData->ncOuter      = static_cast<int64_t>(computeInfo_.ncOuter);
    tilingData->doOuter      = static_cast<int64_t>(computeInfo_.doOuter);
    tilingData->hoOuter      = static_cast<int64_t>(computeInfo_.hoOuter);
    tilingData->woOuter      = static_cast<int64_t>(computeInfo_.woOuter);
    tilingData->ncTail       = static_cast<int64_t>(computeInfo_.ncTail);
    tilingData->doTail       = static_cast<int64_t>(computeInfo_.doTail);
    tilingData->hoTail       = static_cast<int64_t>(computeInfo_.hoTail);
    tilingData->woTail       = static_cast<int64_t>(computeInfo_.woTail);
    tilingData->maxInputSize = static_cast<int64_t>(computeInfo_.maxInputSize);
    tilingData->maxDimOut    = static_cast<int64_t>(computeInfo_.maxDimOut);
}

void AdaptiveAvgPool3dSplitCRegbaseTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "SplitCRegbase: NC=" << input_.nIn * input_.cIn
         << ", useCoreNum=" << computeInfo_.useCoreNum
         << ", inDHW=" << input_.dIn << "x" << input_.hIn << "x" << input_.wIn
         << ", outDHW=" << input_.dOut << "x" << input_.hOut << "x" << input_.wOut
         << ", ncFactor=" << computeInfo_.ncFactor
         << ", doFactor=" << computeInfo_.doFactor
         << ", hoFactor=" << computeInfo_.hoFactor
         << ", woFactor=" << computeInfo_.woFactor
         << ", blockFactor=" << computeInfo_.blockFactor
         << ", maxInputSize=" << computeInfo_.maxInputSize;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

// ---- DoOpTiling / PostTiling / GetTilingKey ----------------------------------

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCRegbaseTiling DoOpTiling start.");
    OP_CHECK_IF(
        DoTilingForUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "DoTilingForUbFactor failed"),
        return ge::GRAPH_FAILED);
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dSplitCRegbaseTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(computeInfo_.useCoreNum));
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dSplitCRegbaseTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_3, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitCRegbaseTiling, 2);

} // namespace optiling
