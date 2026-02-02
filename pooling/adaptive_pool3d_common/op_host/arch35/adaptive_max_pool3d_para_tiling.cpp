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
 * \file adaptive_max_pool3d_parall_pool_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_max_pool3d_tiling.h"
#include "adaptive_max_pool3d_para_tiling.h"

constexpr uint64_t KERNEL_SIZE_LIMIT = 128;
constexpr uint64_t VF_SIZE = 256;
constexpr uint64_t KERNEL_W_LIMIT = 16;
constexpr uint64_t KERNEL_OUT_SIZE_LIMIT = 128;
constexpr uint64_t RESERVE_UB_SIZE = 1024;
constexpr uint64_t MAX_UB_BUFFER_NUM = 3;
constexpr uint64_t MAX_INDEX_UB_BUFFER_NUM = 2;
constexpr uint64_t INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t CAL_KER_THRESHOLD = 10000;
constexpr uint64_t DOUBLE = 2;

namespace optiling {

bool AdaptiveMaxPool3dParaPoolTiling::IsCapable()
{
    computeInfo_.vfLen = VF_SIZE / ge::GetSizeByDataType(input_.xDtype);
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.doFactor = 1;
    computeInfo_.hoFactor = 1;
    computeInfo_.woFactor = 1;

    computeInfo_.kernelDMax = CalKernelMax(input_.dIn, input_.dOut);
    computeInfo_.kernelHMax = CalKernelMax(input_.hIn, input_.hOut);
    computeInfo_.kernelWMax = CalKernelMax(input_.wIn, input_.wOut);

    bool isKernelSizeMeet =
        (computeInfo_.kernelDMax * computeInfo_.kernelHMax * computeInfo_.kernelWMax < KERNEL_SIZE_LIMIT);
    bool isIndexSizeMeet = (input_.dIn * input_.hIn * input_.wIn < INT32_MAX_VALUE);
    bool isNcLenEnough = input_.nIn * input_.cIn >= (computeInfo_.vfLen / 2);
    /* 计算只处理一个窗口占用的UB */
    auto occupyUbSize = CalOccupySize();
    bool isUbSizeEnough = (occupyUbSize <= input_.ubSize - RESERVE_UB_SIZE);
    bool isCapable = isKernelSizeMeet && isIndexSizeMeet && isNcLenEnough && isUbSizeEnough;
    OP_LOGD(
        context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling IsCapable check: %s", isCapable ? "true" : "false");
    return isCapable;
}

uint64_t AdaptiveMaxPool3dParaPoolTiling::CalKernelMax(uint64_t inputSize, uint64_t outputSize)
{
    if (outputSize == 0) {
        OP_LOGE(context_->GetNodeName(), "outputSize is 0, not support");
        return 0;
    }
    uint64_t kernelSize = 1;
    if (outputSize > CAL_KER_THRESHOLD) {
        return (inputSize + outputSize - 1) / outputSize + 1; // 防止计算时间过长
    }
    for (uint64_t i = 0; i < outputSize; i++) {
        auto kernelLeft = (i * inputSize) / outputSize;
        auto kernelRight = ((i + 1) * inputSize + outputSize - 1) / outputSize;
        auto kernelCurrent = kernelRight - kernelLeft;
        kernelSize = kernelCurrent > kernelSize ? kernelCurrent : kernelSize;
    }
    return kernelSize;
}

/*
* inputQue:    vl * diDataLen * hiDataLen * wiDataLenAlign
* maxQue:      diDataLen * hiDataLen * wiDataLenAlign * vl,
               hoNum * woNumAlign * diDataLen * vl,
               vl * doNum * hoNum * woNumAlign
* maxTransQue:   woNumAlign * diDataLen * hiDataLen * vl
                 doNum * hoNum * woNumAlign * vl
* maxInidceQue:      元素个数等于maxQue
* maxInidceTransQue: 元素个数等于maxBuffer
*/

uint64_t AdaptiveMaxPool3dParaPoolTiling::CalOccupySize()
{
    auto ubBlock = 32;

    computeInfo_.alignNum = ubBlock / ge::GetSizeByDataType(input_.xDtype);
    auto doNum = computeInfo_.doFactor;
    auto hoNum = computeInfo_.hoFactor;
    auto woNum = computeInfo_.woFactor;
    auto woNumAlign = Ops::Base::CeilAlign(woNum, computeInfo_.alignNum);

    auto diDataLen = computeInfo_.doFactor * computeInfo_.kernelDMax;
    auto hiDataLen = computeInfo_.hoFactor * computeInfo_.kernelHMax;
    auto wiDataLen = computeInfo_.woFactor * computeInfo_.kernelWMax;
    auto wiDataLenAlign = Ops::Base::CeilAlign(wiDataLen, computeInfo_.alignNum);

    auto maxD = std::max(doNum, diDataLen);
    auto maxH = std::max(hoNum, hiDataLen);
    auto maxW = std::max(woNumAlign, wiDataLenAlign);

    computeInfo_.maxInputSize = maxD * maxH * maxW * computeInfo_.ncFactor;
    auto occupySize = computeInfo_.maxInputSize * ge::GetSizeByDataType(input_.xDtype) * MAX_UB_BUFFER_NUM +
                      computeInfo_.maxInputSize * ge::GetSizeByDataType(input_.indicesDtype) * MAX_INDEX_UB_BUFFER_NUM;

    return occupySize;
}
ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::InitUbFactor()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling init ubfactor start.");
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

    // auto hoFactorMax = KERNEL_SIZE_LIMIT / computeInfo_.woFactor;
    // computeInfo_.hoFactor = std::min(input_.hOut, hoFactorMax);
    // computeInfo_.hoFactor = (computeInfo_.hoFactor == 0 ? 1 : computeInfo_.hoFactor);

    // auto doFactorMax = KERNEL_SIZE_LIMIT / (computeInfo_.hoFactor * computeInfo_.woFactor);
    // computeInfo_.doFactor = std::min(input_.dOut, doFactorMax);
    // computeInfo_.doFactor = (computeInfo_.doFactor == 0 ? 1 : computeInfo_.doFactor);
    return ge::GRAPH_SUCCESS;
}
void AdaptiveMaxPool3dParaPoolTiling::BinarySearch(uint64_t& initFactor)
{
    int64_t left = 1;
    int64_t right = initFactor;
    int64_t bestSplit = 1;
    auto availableSize = input_.ubSize - RESERVE_UB_SIZE;

    while (left <= right) {
        int64_t mid = left + (right - left) / DOUBLE;
        initFactor = mid;
        auto occupyUbSize = CalOccupySize();
        if (occupyUbSize < availableSize && initFactor > 1) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::SearchUbfactor()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling Search ubfactor start.");

    BinarySearch(computeInfo_.doFactor);
    BinarySearch(computeInfo_.hoFactor);
    BinarySearch(computeInfo_.woFactor);

    // auto availableSize = input_.ubSize - RESERVE_UB_SIZE;
    // auto occupyUbSize = CalOccupySize();

    // while (occupyUbSize > availableSize && computeInfo_.doFactor > 1) {
    //     computeInfo_.doFactor -= 1;
    //     occupyUbSize = CalOccupySize();
    // }
    // while (occupyUbSize > availableSize && computeInfo_.hoFactor > 1) {
    //     computeInfo_.hoFactor -= 1;
    //     occupyUbSize = CalOccupySize();
    // }
    // while (occupyUbSize > availableSize && computeInfo_.woFactor > 1) {
    //     computeInfo_.woFactor -= 1;
    //     occupyUbSize = CalOccupySize();
    // }

    OP_LOGD(
        context_->GetNodeName(), "doFactor = %lu, hoFactor = %lu, woFactor = %lu", computeInfo_.doFactor,
        computeInfo_.hoFactor, computeInfo_.woFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling DoOpTiling start.");
    OP_CHECK_IF(
        InitUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling init ubfactor failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        SearchUbfactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling search ubfactor failed"),
        return ge::GRAPH_FAILED);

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
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void AdaptiveMaxPool3dParaPoolTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dParaKernelTilingData>();

    tilingData->N = input_.nIn;
    tilingData->C = input_.cIn;
    tilingData->Di = input_.dIn;
    tilingData->Hi = input_.hIn;
    tilingData->Wi = input_.wIn;
    tilingData->Do = input_.dOut;
    tilingData->Ho = input_.hOut;
    tilingData->Wo = input_.wOut;
    tilingData->useCoreNum = computeInfo_.useCoreNum;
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
}

void AdaptiveMaxPool3dParaPoolTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", dInDim: " << input_.dIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", dOutDim: " << input_.dOut;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", useCoreNum: " << computeInfo_.useCoreNum;
    info << ", blockFactor: " << computeInfo_.blockFactor;
    info << ", blockTail: " << computeInfo_.blockTail;
    info << ", ncFactor: " << computeInfo_.ncFactor;
    info << ", doFactor: " << computeInfo_.doFactor;
    info << ", hoFactor: " << computeInfo_.hoFactor;
    info << ", woFactor: " << computeInfo_.woFactor;
    info << ", ncOuter: " << computeInfo_.ncOuter;
    info << ", doOuter: " << computeInfo_.doOuter;
    info << ", hoOuter: " << computeInfo_.hoOuter;
    info << ", woOuter: " << computeInfo_.woOuter;
    info << ", ncTail: " << computeInfo_.ncTail;
    info << ", doTail: " << computeInfo_.doTail;
    info << ", hoTail: " << computeInfo_.hoTail;
    info << ", woTail: " << computeInfo_.woTail;
    info << ", maxInputSize: " << computeInfo_.maxInputSize;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveMaxPool3dParaPoolTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling GetTilingKey start.");
    return GET_TPL_TILING_KEY(TPL_MODE_0, TPL_DYTPE_0, TPL_MULTI_MODE_0);
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling PostTiling start.");
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("AdaptiveMaxPool3d", AdaptiveMaxPool3dParaPoolTiling, 0);
} // namespace optiling
