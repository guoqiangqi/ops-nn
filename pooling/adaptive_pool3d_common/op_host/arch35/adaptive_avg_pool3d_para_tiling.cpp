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
 * \file adaptive_avg_pool3d_para_pool_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool3d_para_tiling.h"

constexpr uint64_t KERNEL_SIZE_LIMIT = 128;
constexpr uint64_t RESERVE_UB_SIZE = 0;
constexpr uint64_t MAX_UB_BUFFER_NUM = 2;
constexpr uint64_t INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t DOUBLE = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;

namespace optiling {

bool AdaptiveAvgPool3dParaPoolTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return ge::GRAPH_FAILED);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling only support attr data_format NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        OP_LOGE(context_->GetNodeName(), "Get xDtype size is 0, not support");
        return false;
    }
    computeInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    computeInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    computeInfo_.availableUbSize = input_.ubSize - RESERVE_UB_SIZE;
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.woFactor = 1;
    computeInfo_.hoFactor = 1;
    computeInfo_.doFactor = 1;

    computeInfo_.kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    computeInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    computeInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    bool isKernelSizeMeet =
        (computeInfo_.kernelDMax * computeInfo_.kernelHMax * computeInfo_.kernelWMax < KERNEL_SIZE_LIMIT);
    bool isNcLenEnough = input_.nIn * input_.cIn >= (computeInfo_.vfLen / DOUBLE);
    /* 计算只处理一个窗口占用的UB */
    auto occupyUbSize = CalOccupySize();
    bool isUbSizeEnough = (occupyUbSize <= computeInfo_.availableUbSize);
    bool isCapable = isKernelSizeMeet && isNcLenEnough && isUbSizeEnough;
    OP_LOGD(
        context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling IsCapable check: %s", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool3dParaPoolTiling::CalMaxUbSplitSize()
{
    auto doNum = computeInfo_.doFactor;
    auto hoNum = computeInfo_.hoFactor;
    auto woNum = computeInfo_.woFactor;
    auto woNumAlign = Ops::Base::CeilAlign(woNum, computeInfo_.alignNum);

    auto wiDataLen = computeInfo_.woFactor * computeInfo_.kernelWMax;
    auto hiDataLen = computeInfo_.hoFactor * computeInfo_.kernelHMax;
    auto diDataLen = computeInfo_.doFactor * computeInfo_.kernelDMax;
    auto wiDataLenAlign = Ops::Base::CeilAlign(wiDataLen, computeInfo_.alignNum);

    auto maxD = std::max(doNum, diDataLen);
    auto maxH = std::max(hoNum, hiDataLen);
    auto maxW = std::max(woNumAlign, wiDataLenAlign);
    /* 转置接口需要按16对齐 */
    auto maxDhw = Ops::Base::CeilAlign(maxD * maxH * maxW, TRANS_ADDR_LEN);
    computeInfo_.maxInputSize = maxDhw * computeInfo_.ncFactor;
    uint64_t vfLenInt = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(ge::DT_INT32);
    computeInfo_.maxDimOut = std::max({doNum, hoNum, woNum});
    computeInfo_.maxDimOut = Ops::Base::CeilAlign(computeInfo_.maxDimOut, vfLenInt);
}

void AdaptiveAvgPool3dParaPoolTiling::CalUbBlockFactor()
{
    computeInfo_.doOuter = Ops::Base::CeilDiv(input_.dOut, computeInfo_.doFactor);
    computeInfo_.doTail = input_.dOut - (computeInfo_.doOuter - 1) * computeInfo_.doFactor;
    computeInfo_.hoOuter = Ops::Base::CeilDiv(input_.hOut, computeInfo_.hoFactor);
    computeInfo_.hoTail = input_.hOut - (computeInfo_.hoOuter - 1) * computeInfo_.hoFactor;
    computeInfo_.woOuter = Ops::Base::CeilDiv(input_.wOut, computeInfo_.woFactor);
    computeInfo_.woTail = input_.wOut - (computeInfo_.woOuter - 1) * computeInfo_.woFactor;
    computeInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, computeInfo_.ncFactor);
    computeInfo_.ncTail = input_.nIn * input_.cIn - (computeInfo_.ncOuter - 1) * computeInfo_.ncFactor;

    /* 总共的UB块 */
    computeInfo_.totalOuter = computeInfo_.ncOuter * computeInfo_.woOuter * computeInfo_.hoOuter * computeInfo_.doOuter;
    computeInfo_.blockFactor = Ops::Base::CeilDiv(computeInfo_.totalOuter, input_.coreNum);
    computeInfo_.useCoreNum = Ops::Base::CeilDiv(computeInfo_.totalOuter, computeInfo_.blockFactor);
    computeInfo_.blockTail = computeInfo_.totalOuter - (computeInfo_.useCoreNum - 1) * computeInfo_.blockFactor;
}

/*
* inputQue:    vl * diDataLen * hiDataLen * wiDataLenAlign
* avgQue:      diDataLen * hiDataLen * wiDataLenAlign * vl,
               hoNum * woNumAlign * diDataLen * vl,
               vl * doNum * hoNum * woNumAlign
* avgTransQue:   woNumAlign * diDataLen * hiDataLen * vl
                 doNum * hoNum * woNumAlign * vl
* startIdxBuf:   大小为maxDimOut
* kerSizeBuf:    各轴对应的factor大小
*/
uint64_t AdaptiveAvgPool3dParaPoolTiling::CalOccupySize()
{
    CalMaxUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    auto occupySize = computeInfo_.maxInputSize * ge::GetSizeByDataType(input_.xDtype) +
                      computeInfo_.maxInputSize * ge::GetSizeByDataType(ge::DT_FLOAT) * MAX_UB_BUFFER_NUM +
                      Ops::Base::CeilAlign(computeInfo_.maxDimOut * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
                      Ops::Base::CeilAlign(computeInfo_.doFactor * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
                      Ops::Base::CeilAlign(computeInfo_.hoFactor * ge::GetSizeByDataType(ge::DT_INT32), dataBlock) +
                      Ops::Base::CeilAlign(computeInfo_.woFactor * ge::GetSizeByDataType(ge::DT_INT32), dataBlock);
    return occupySize;
}

void AdaptiveAvgPool3dParaPoolTiling::BinarySearch(uint64_t& initFactor)
{
    if (initFactor <= 1) {
        return;
    }
    uint64_t left = 1;
    uint64_t right = initFactor;
    uint64_t bestSplit = 1;

    while (left <= right) {
        uint64_t mid = left + (right - left) / DOUBLE;
        initFactor = mid;
        auto occupyUbSize = CalOccupySize();
        if (occupyUbSize < computeInfo_.availableUbSize && initFactor > 1) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    initFactor = bestSplit;
}

void AdaptiveAvgPool3dParaPoolTiling::SearchOuterSingle(uint64_t& initFactor)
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

ge::graphStatus AdaptiveAvgPool3dParaPoolTiling::SearchUbFactor()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling search ubfactor start.");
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

    OP_LOGD(
        context_->GetNodeName(), "doFactor = %lu, hoFactor = %lu, woFactor = %lu", computeInfo_.doFactor,
        computeInfo_.hoFactor, computeInfo_.woFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dParaPoolTiling::SearchOuter()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling search outer start.");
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

    OP_LOGD(
        context_->GetNodeName(), "doFactor = %lu, hoFactor = %lu, woFactor = %lu", computeInfo_.doFactor,
        computeInfo_.hoFactor, computeInfo_.woFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dParaPoolTiling::InitUbFactor()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling init ubfactor start.");
    auto kernelD = computeInfo_.kernelDMax;
    auto kernelH = computeInfo_.kernelHMax;
    auto kernelW = computeInfo_.kernelWMax;
    OP_CHECK_IF(
        (kernelW <= 0 || kernelH <= 0 || kernelD <= 0),
        OP_LOGE(context_->GetNodeName(), "Kernel size <= 0, not support"), return ge::GRAPH_FAILED);

    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.woFactor = input_.wOut;
    computeInfo_.hoFactor = input_.hOut;
    computeInfo_.doFactor = input_.dOut;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dParaPoolTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling DoOpTiling start.");
    OP_CHECK_IF(
        InitUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling init ubfactor failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        SearchUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling search ubfactor failed"),
        return ge::GRAPH_FAILED);

    CalUbBlockFactor();
    OP_CHECK_IF(
        SearchOuter() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling search outer failed"),
        return ge::GRAPH_FAILED);

    CalUbBlockFactor();
    CalMaxUbSplitSize();

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dParaPoolTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dParaKernelTilingData>();

    tilingData->useCoreNum = computeInfo_.useCoreNum;
    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->blockFactor = computeInfo_.blockFactor;
    tilingData->blockTail = computeInfo_.blockTail;
    tilingData->ncFactor = computeInfo_.ncFactor;
    tilingData->doFactor = computeInfo_.doFactor;
    tilingData->hoFactor = computeInfo_.hoFactor;
    tilingData->woFactor = computeInfo_.woFactor;
    tilingData->ncOuter = computeInfo_.ncOuter;
    tilingData->doOuter = computeInfo_.doOuter;
    tilingData->hoOuter = computeInfo_.hoOuter;
    tilingData->woOuter = computeInfo_.woOuter;
    tilingData->ncTail = computeInfo_.ncTail;
    tilingData->doTail = computeInfo_.doTail;
    tilingData->hoTail = computeInfo_.hoTail;
    tilingData->woTail = computeInfo_.woTail;
    tilingData->maxInputSize = computeInfo_.maxInputSize;
    tilingData->maxDimOut = computeInfo_.maxDimOut;
}

void AdaptiveAvgPool3dParaPoolTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", useCoreNum: " << computeInfo_.useCoreNum;
    info << ", dInDim: " << input_.dIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", dOutDim: " << input_.dOut;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", blockFactor: " << computeInfo_.blockFactor;
    info << ", blockTail: " << computeInfo_.blockTail;
    info << ", ncFactor: " << computeInfo_.ncFactor;
    info << ", doFactor: " << computeInfo_.doFactor;
    info << ", hoFactor: " << computeInfo_.hoFactor;
    info << ", woFactor: " << computeInfo_.woFactor;
    info << ", doOuter: " << computeInfo_.doOuter;
    info << ", hoOuter: " << computeInfo_.hoOuter;
    info << ", woOuter: " << computeInfo_.woOuter;
    info << ", ncOuter: " << computeInfo_.ncOuter;
    info << ", ncTail: " << computeInfo_.ncTail;
    info << ", doTail: " << computeInfo_.doTail;
    info << ", hoTail: " << computeInfo_.hoTail;
    info << ", woTail: " << computeInfo_.woTail;
    info << ", maxInputSize: " << computeInfo_.maxInputSize;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dParaPoolTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling GetTilingKey start.");
    int64_t maxIdxValue = std::max({input_.dIn * input_.dOut, input_.hIn * input_.hOut, input_.wIn * input_.wOut});
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < INT32_MAX_VALUE ? TPL_INT32_UINT32 : TPL_INT64_UINT64;

    return GET_TPL_TILING_KEY(TPL_MODE_0, idxTypeMode, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dParaPoolTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dParaPoolTiling PostTiling start.");
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dParaPoolTiling, 0);
} // namespace optiling
