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
 * \file alias_copy_custom.h
 * \brief
 */
#ifndef __ALIAS_COPY_CUSTOM_H__
#define __ALIAS_COPY_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "alias_copy_custom_tiling_data.h"
#include "alias_copy_custom_tiling_key.h"

namespace NsAliasCopyCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class AliasCopyCustom {
public:
    __aicore__ inline AliasCopyCustom() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR output, AliasCopyCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);

private:
    // Pipe和队列声明
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    
    // GM Tensor声明
    GlobalTensor<float> selfGm;
    GlobalTensor<float> outputGm;
    
    // Tiling参数
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    static constexpr uint16_t VECTOR_LENGTH = 256;
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
};

__aicore__ inline void AliasCopyCustom::Init(GM_ADDR self, GM_ADDR output, AliasCopyCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * elementsPerCore;

    selfGm.SetGlobalBuffer((__gm__ float*)self + coreStart, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ float*)output + coreStart, elementsPerCore);

    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void AliasCopyCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

__aicore__ inline void AliasCopyCustom::CopyIn(uint32_t loopIdx)
{
    LocalTensor<float> selfLocal = inQueue.AllocTensor<float>();
    uint32_t offset = loopIdx * this->tileSize;
    uint32_t dataSize = this->tileSize * sizeof(float);
    if (dataSize % 32 == 0) {
        DataCopy(selfLocal, selfGm[offset], this->tileSize);
    } else {
        DataCopyPad(selfLocal, selfGm[offset],
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0},
                    {false, 0, 0, 0});
    }
    inQueue.EnQue(selfLocal);
}

__aicore__ inline void AliasCopyCustom::CopyOut(uint32_t loopIdx)
{
    LocalTensor<float> outputLocal = outQueue.DeQue<float>();
    uint32_t offset = loopIdx * this->tileSize;
    uint32_t dataSize = this->tileSize * sizeof(float);
    if (dataSize % 32 == 0) {
        DataCopy(outputGm[offset], outputLocal, this->tileSize);
    } else {
        DataCopyPad(outputGm[offset], outputLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
    }
    outQueue.FreeTensor(outputLocal);
}

__aicore__ inline void AliasCopyCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> selfLocal = inQueue.DeQue<float>();
    LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();

    // Directly copy data from input UB to output UB
    DataCopy(outputLocal, selfLocal, this->tileSize);

    outQueue.EnQue<float>(outputLocal);
    inQueue.FreeTensor(selfLocal);
}

} // namespace NsAliasCopyCustom
#endif // ALIAS_COPY_CUSTOM_H
