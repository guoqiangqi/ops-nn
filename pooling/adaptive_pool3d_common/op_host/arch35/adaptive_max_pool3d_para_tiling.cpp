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

constexpr uint64_t TILING_KEY_PARALL_KERNEL_FLOAT = 320000;
constexpr uint64_t TILING_KEY_PARALL_KERNEL_HALF = 321000;
constexpr uint64_t TILING_KEY_PARALL_KERNEL_BF16 = 322000;
constexpr uint64_t KERNEL_SIZE_LIMIT = 128;
constexpr uint64_t VF_SIZE = 256;
constexpr uint64_t KERNEL_W_LIMIT = 16;
constexpr uint64_t KERNEL_OUT_SIZE_LIMIT = 128;
constexpr uint64_t RESERVE_UB_SIZE = 1024;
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

    OP_LOGD(context_->GetNodeName(), "AdaptiveMaxPool3dParaPoolTiling IsCapable check: %s", isCapable ? "true" : "false");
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
* transBuffer: diDataLen * hiDataLen * wiDataLenAlign * vl,
               hoNum * diDataLen * woNumAlign * vl,
* maxBuffer:   woNumAlign * diDataLen * hiDataLen * vl
               doNum * hoNum * woNumAlign * vl
* maxInidceBuffer:  元素个数等于maxBuffer
* maxInidceTrans:   hoNum * diDataLen * woNumAlign * vl
* maxOutQue复用transBuffer的空间
* maxIndicesOutQue复用maxInidceTrans的空间
*
* assistIndex:   diDataLen * hiDataLen * vl
/* mask的size需要转换成bit
* mask:          diDataLen * hiDataLen * vl / 8
* maskNan:       diDataLen * hiDataLen * vl / 8
*/

uint64_t AdaptiveMaxPool3dParaPoolTiling::CalOccupySize()
{
    auto ubBlock = 32;

    auto doNum = calInfo_.doFactor;
    auto hoNum = calInfo_.hoFactor;
    auto woNum = calInfo_.woFactor;
    auto woNumAlign = Ops::Base::CeilAlign(woNum, calInfo_.alignNum);

    auto diDataLen = calInfo_.doFactor * calInfo_.kernelDMax;
    auto hiDataLen = calInfo_.hoFactor * calInfo_.kernelHMax;
    auto wiDataLen = calInfo_.woFactor * calInfo_.kernelWMax;
    auto wiDataLenAlign = Ops::Base::CeilAlign(wiDataLen, calInfo_.alignNum);

    auto inputQueSize = diDataLen * hiDataLen * wiDataLenAlign;
    auto transBufferSize = diDataLen * hiDataLen * wiDataLenAlign;
    auto maxBufferSize = woNumAlign * diDataLen * hiDataLen;
    auto maxValueSize = (inputQueSize + transBufferSize + maxBufferSize) * VF_SIZE;

    auto maxInidceBufferSize = maxBufferSize;
    auto maxInidceTransSize = hoNum * diDataLen * woNumAlign;
    auto assistIndex = diDataLen * hiDataLen;
    auto maxIndicesSize = (maxInidceBufferSize + maxInidceTransSize + assistIndex) * VF_SIZE;
    if (sizeof(input_.xDtype) != sizeof(ge::DT_INT32)) {
        maxIndicesSize = maxIndicesSize * 2; // xDtye是B16时，indicss按2*vflen对齐
    }
    auto maskSize = diDataLen * hiDataLen * VF_SIZE / 8 * 2;  // 2个mask

    calInfo_.maxInputSize = inputQueSize * calInfo_.vfLen;
    calInfo_.maxAssistSize = assistIndex * calInfo_.vfLen;
    calInfo_.maxMaskSize = (diDataLen * hiDataLen) * calInfo_.vfLen / 8 / 2;

    std::cout << "calInfo_.maxInputSize====:" << calInfo_.maxInputSize << std::endl;
    std::cout << "calInfo_.maxAssistSize====:" << calInfo_.maxAssistSize << std::endl;
    std::cout << "calInfo_.maxMaskSize====:" << calInfo_.maxMaskSize << std::endl;

    return maxIndicesSize + maxIndicesSize + maskSize;
}
ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::InitUbFactor()
{
    auto kernelD = calInfo_.kernelDMax;
    auto kernelH = calInfo_.kernelHMax;
    auto kernelW = calInfo_.kernelWMax;
    OP_CHECK_IF((kernelW <= 0 || kernelH <= 0 || kernelD <= 0),
                OP_LOGE(context_->GetNodeName(), "Kernel size <= 0, not support"), return ge::GRAPH_FAILED);

    calInfo_.ncFactor = calInfo_.vfLen;
    calInfo_.woFactor = std::min(input_.wOut, KERNEL_W_LIMIT / kernelW);

    auto hoFactorMax = KERNEL_SIZE_LIMIT / calInfo_.woFactor;
    calInfo_.hoFactor = std::min(input_.hOut, hoFactorMax);
    calInfo_.hoFactor = (calInfo_.hoFactor == 0 ? 1 : calInfo_.hoFactor);

    auto doFactorMax = KERNEL_SIZE_LIMIT / (calInfo_.hoFactor * calInfo_.woFactor);
    calInfo_.doFactor = std::min(input_.dOut, doFactorMax);
    calInfo_.doFactor = (calInfo_.doFactor == 0 ? 1 : calInfo_.doFactor);
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::SearchUbfactor()
{
    InitUbFactor();
    auto availableSize = input_.ubSize - RESERVE_UB_SIZE;
    auto occupyUbSize = CalOccupySize();
    while(occupyUbSize > availableSize && calInfo_.doFactor > 1) {
        calInfo_.doFactor -= 1;
        occupyUbSize = CalOccupySize();
    }
    while(occupyUbSize > availableSize && calInfo_.hoFactor > 1) {
        calInfo_.hoFactor -= 1;
        occupyUbSize = CalOccupySize();
    }
    while(occupyUbSize > availableSize && calInfo_.woFactor > 1) {
        calInfo_.woFactor -= 1;
        occupyUbSize = CalOccupySize();
    }

    OP_CHECK_IF((calInfo_.doFactor <= 0 || calInfo_.hoFactor <= 0 || calInfo_.woFactor <= 0),
        OP_LOGE(context_->GetNodeName(), "Handle kernelsize <= 0, not support"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3dParaPoolTiling::DoOpTiling()
{
    SearchUbfactor();
    calInfo_.ncFactor = VF_SIZE / sizeof(input_.xDtype);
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

    std::cout << "calInfo_.totalOuter====:" << calInfo_.totalOuter << std::endl;
    std::cout << "calInfo_.blockFactor====:" << calInfo_.blockFactor << std::endl;
    std::cout << "calInfo_.useCoreNum====:" << calInfo_.useCoreNum << std::endl;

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
    tilingData->maxAssistSize = calInfo_.maxAssistSize;
    tilingData->maxMaskSize = calInfo_.maxMaskSize;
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
