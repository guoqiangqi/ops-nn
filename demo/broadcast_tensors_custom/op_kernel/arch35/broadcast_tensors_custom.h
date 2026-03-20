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
 * \file broadcast_tensors_custom.h
 * \brief
 */
#ifndef __BROADCAST_TENSORS_CUSTOM_H__
#define __BROADCAST_TENSORS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "broadcast_tensors_custom_tiling_data.h"
#include "broadcast_tensors_custom_tiling_key.h"

namespace NsBroadcastTensorsCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class BroadcastTensorsCustom {
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    static constexpr uint16_t VECTOR_LENGTH = 256;
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

public:
    __aicore__ inline BroadcastTensorsCustom(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, BroadcastTensorsCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);
};

__aicore__ inline void BroadcastTensorsCustom::Init(GM_ADDR input, GM_ADDR output, BroadcastTensorsCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * elementsPerCore;

    inputGm.SetGlobalBuffer((__gm__ float*)input + coreStart, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ float*)output + coreStart, elementsPerCore);

    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void BroadcastTensorsCustom::CopyIn(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
    uint32_t offset = loopIdx * this->tileSize;
    uint32_t dataSize = this->tileSize * sizeof(float);
    if (dataSize % 32 == 0) {
        DataCopy(xLocal, inputGm[offset], this->tileSize);
    } else {
        DataCopyPad(xLocal, inputGm[offset],
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0},
                    {false, 0, 0, 0});
    }
    inQueue.EnQue(xLocal);
}

__aicore__ inline void BroadcastTensorsCustom::CopyOut(uint32_t loopIdx)
{
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    uint32_t offset = loopIdx * this->tileSize;
    uint32_t dataSize = this->tileSize * sizeof(float);
    if (dataSize % 32 == 0) {
        DataCopy(outputGm[offset], outLocal, this->tileSize);
    } else {
        DataCopyPad(outputGm[offset], outLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
    }
    outQueue.FreeTensor(outLocal);
}

__aicore__ inline void BroadcastTensorsCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

    // Broadcast: 直接复制输入到输出
    DataCopy(outLocal, xLocal, this->tileSize);

    outQueue.EnQue<float>(outLocal);
    inQueue.FreeTensor(xLocal);
}

__aicore__ inline void BroadcastTensorsCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsBroadcastTensorsCustom
#endif // BROADCAST_TENSORS_CUSTOM_H