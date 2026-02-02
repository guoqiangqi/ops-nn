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

constexpr uint64_t CAL_KER_THRESHOLD = 10000;

namespace optiling {

bool AdaptiveMaxPool3dParaPoolTiling::IsCapable()
{
    calInfo_.vfLen = VF_SIZE / sizeof(input_.xDtype);
    calInfo_.ncFactor = calInfo_.vfLen;
    calInfo_.doFactor = 1;
    calInfo_.hoFactor = 1;
    calInfo_.woFactor = 1;

    calInfo_.kernelDMax = CalKernelMax(input_.dIn, input_.dOut);
    calInfo_.kernelHMax = CalKernelMax(input_.hIn, input_.hOut);
    calInfo_.kernelWMax = CalKernelMax(input_.wIn, input_.wOut);

    bool kernelSizeMax = (calInfo_.kernelDMax * calInfo_.kernelHMax * calInfo_.kernelWMax < KERNEL_SIZE_LIMIT);
    bool isNcLenEnough = input_.nIn * input_.cIn >= (calInfo_.vfLen / 2);

    /* 计算只处理一个窗口占用的UB */
    auto occupyUbSize = CalOccupySize();
    bool isCapable = kernelSizeMax && isNcLenEnough && occupyUbSize <= input_.ubSize;

    std::cout << "calInfo_.kernelDMax====:" << calInfo_.kernelDMax << std::endl;
    std::cout << "calInfo_.kernelHMax====:" << calInfo_.kernelHMax << std::endl;
    std::cout << "calInfo_.kernelWMax====:" << calInfo_.kernelWMax << std::endl;
    std::cout << "input_.ubSize====:" << input_.ubSize << std::endl;

    OP_LOGD(
        context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling IsCapable check: %s", isCapable ? "true" : "false");
    return isCapable;
}

uint64_t AdaptiveMaxPool3dParaPoolTiling::CalKernelMax(uint64_t inputSize, uint64_t outputSize)
{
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
* maxBuffer:   woNumAlign * diDataLen * hiDataLen * vl
               doNum * hoNum * woNumAlign * vl
* maxInidceQue:    元素个数等于maxQue
* maxInidceBuffer: 元素个数等于maxBuffer

*/

uint64_t AdaptiveMaxPool3dParaPoolTiling::CalOccupySize()
{
    auto ubBlock = 32;

    calInfo_.alignNum = ubBlock / sizeof(input_.xDtype);
    auto doNum = calInfo_.doFactor;
    auto hoNum = calInfo_.hoFactor;
    auto woNum = calInfo_.woFactor;
    auto woNumAlign = Ops::Base::CeilAlign(woNum, calInfo_.alignNum);

    auto diDataLen = calInfo_.doFactor * calInfo_.kernelDMax;
    auto hiDataLen = calInfo_.hoFactor * calInfo_.kernelHMax;
    auto wiDataLen = calInfo_.woFactor * calInfo_.kernelWMax;
    auto wiDataLenAlign = Ops::Base::CeilAlign(wiDataLen, calInfo_.alignNum);
    std::cout << "diDataLen====:" << diDataLen << std::endl;
    std::cout << "hiDataLen====:" << hiDataLen << std::endl;
    std::cout << "wiDataLen====:" << wiDataLen << std::endl;

    auto maxD = std::max(doNum, diDataLen);
    auto maxH = std::max(hoNum, hiDataLen);
    auto maxW = std::max(woNumAlign, wiDataLenAlign);
    std::cout << "maxD====:" << maxD << std::endl;
    std::cout << "maxH====:" << maxH << std::endl;
    std::cout << "maxW====:" << maxW << std::endl;

    auto maxInputSize = maxD * maxH * maxW * calInfo_.ncFactor;

    auto occupySize = maxInputSize * sizeof(input_.xDtype) * MAX_UB_BUFFER_NUM +
                      maxInputSize * sizeof(input_.indicesDtype) * MAX_INDEX_UB_BUFFER_NUM;

    calInfo_.maxInputSize = maxInputSize * sizeof(input_.xDtype);
    calInfo_.maxIndexSize = maxInputSize * sizeof(input_.indicesDtype);

    return occupySize;
}
ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::InitUbFactor()
{
    auto kernelD = calInfo_.kernelDMax;
    auto kernelH = calInfo_.kernelHMax;
    auto kernelW = calInfo_.kernelWMax;
    OP_CHECK_IF(
        (kernelW <= 0 || kernelH <= 0 || kernelD <= 0),
        OP_LOGE(context_->GetNodeName(), "Kernel size <= 0, not support"), return ge::GRAPH_FAILED);

    calInfo_.ncFactor = calInfo_.vfLen;
    calInfo_.woFactor = std::min(input_.wOut, KERNEL_W_LIMIT / kernelW);

    auto hoFactorMax = KERNEL_SIZE_LIMIT / calInfo_.woFactor;
    calInfo_.hoFactor = std::min(input_.hOut, hoFactorMax);
    calInfo_.hoFactor = (calInfo_.hoFactor == 0 ? 1 : calInfo_.hoFactor);

    auto doFactorMax = KERNEL_SIZE_LIMIT / (calInfo_.hoFactor * calInfo_.woFactor);
    calInfo_.doFactor = std::min(input_.dOut, doFactorMax);
    calInfo_.doFactor = (calInfo_.doFactor == 0 ? 1 : calInfo_.doFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::SearchUbfactor()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling Search ubfactor start.");

    std::cout << "init.factor====" << std::endl;
    std::cout << "init.ncFactor====:" << calInfo_.ncFactor << std::endl;
    std::cout << "init.hoFactor====:" << calInfo_.hoFactor << std::endl;
    std::cout << "init.woFactor====:" << calInfo_.woFactor << std::endl;
    std::cout << "init.woFactor====:" << calInfo_.woFactor << std::endl;

    auto availableSize = input_.ubSize - RESERVE_UB_SIZE;
    auto occupyUbSize = CalOccupySize();

    std::cout << "availableSize====:" << availableSize << std::endl;
    std::cout << "occupyUbSize====:" << occupyUbSize << std::endl;

    while (occupyUbSize > availableSize && calInfo_.doFactor > 1) {
        calInfo_.doFactor -= 1;
        occupyUbSize = CalOccupySize();
    }
    while (occupyUbSize > availableSize && calInfo_.hoFactor > 1) {
        calInfo_.hoFactor -= 1;
        occupyUbSize = CalOccupySize();
    }
    while (occupyUbSize > availableSize && calInfo_.woFactor > 1) {
        calInfo_.woFactor -= 1;
        occupyUbSize = CalOccupySize();
    }

    OP_LOGD(
        context_->GetNodeName(), "doFactor = %ld, doFactor = %ld, doFactor = %ld", calInfo_.doFactor, calInfo_.hoFactor,
        calInfo_.woFactor);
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

    calInfo_.doOuter = Ops::Base::CeilDiv(input_.dOut, calInfo_.doFactor);
    calInfo_.doTail = input_.dOut - (calInfo_.doOuter - 1) * calInfo_.doFactor;
    calInfo_.hoOuter = Ops::Base::CeilDiv(input_.hOut, calInfo_.hoFactor);
    calInfo_.hoTail = input_.hOut - (calInfo_.hoOuter - 1) * calInfo_.hoFactor;
    calInfo_.woOuter = Ops::Base::CeilDiv(input_.wOut, calInfo_.woFactor);
    calInfo_.woTail = input_.wOut - (calInfo_.woOuter - 1) * calInfo_.woFactor;
    calInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, calInfo_.ncFactor);
    calInfo_.ncTail = input_.nIn * input_.cIn - (calInfo_.ncOuter - 1) * calInfo_.ncFactor;

    /* 总共的UB块 */
    calInfo_.totalOuter = calInfo_.ncOuter * calInfo_.woOuter * calInfo_.hoOuter * calInfo_.doOuter;
    calInfo_.blockFactor = Ops::Base::CeilDiv(calInfo_.totalOuter, input_.coreNum);
    calInfo_.useCoreNum = Ops::Base::CeilDiv(calInfo_.totalOuter, calInfo_.blockFactor);
    calInfo_.blockTail = calInfo_.totalOuter - (calInfo_.useCoreNum - 1) * calInfo_.blockFactor;

    std::cout << "final.totalOuter====:" << calInfo_.totalOuter << std::endl;
    std::cout << "final.ncFactor====:" << calInfo_.ncFactor << std::endl;
    std::cout << "final.doFactor====:" << calInfo_.doFactor << std::endl;
    std::cout << "final.hoFactor====:" << calInfo_.hoFactor << std::endl;
    std::cout << "final.woFactor====:" << calInfo_.woFactor << std::endl;
    std::cout << "final.blockFactor====:" << calInfo_.blockFactor << std::endl;
    std::cout << "final.useCoreNum====:" << calInfo_.useCoreNum << std::endl;
    std::cout << "final.maxInputSize====:" << calInfo_.maxInputSize << std::endl;
    std::cout << "final.maxIndexSize====:" << calInfo_.maxIndexSize << std::endl;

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
    tilingData->useCoreNum = calInfo_.useCoreNum;
    tilingData->blockFactor = calInfo_.blockFactor;
    tilingData->blockTail = calInfo_.blockTail;
    tilingData->ncFactor = calInfo_.ncFactor;
    tilingData->doFactor = calInfo_.doFactor;
    tilingData->hoFactor = calInfo_.hoFactor;
    tilingData->woFactor = calInfo_.woFactor;
    tilingData->ncOuter = calInfo_.ncOuter;
    tilingData->doOuter = calInfo_.doOuter;
    tilingData->hoOuter = calInfo_.hoOuter;
    tilingData->woOuter = calInfo_.woOuter;
    tilingData->ncTail = calInfo_.ncTail;
    tilingData->doTail = calInfo_.doTail;
    tilingData->hoTail = calInfo_.hoTail;
    tilingData->woTail = calInfo_.woTail;
    tilingData->maxInputSize = calInfo_.maxInputSize;
    tilingData->maxIndexSize = calInfo_.maxIndexSize;
}

uint64_t AdaptiveMaxPool3dParaPoolTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling GetTilingKey start.");
    return GET_TPL_TILING_KEY(TPL_MODE_0, TPL_DYTPE_0, TPL_MULTI_MODE_0);
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling PostTiling start.");
    context_->SetBlockDim(calInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("AdaptiveMaxPool3d", AdaptiveMaxPool3dParaPoolTiling, 0);
} // namespace optiling
