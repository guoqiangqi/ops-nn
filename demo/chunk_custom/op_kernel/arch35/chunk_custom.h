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
 * \file chunk_custom.h
 * \brief
 */
#ifndef __CHUNK_CUSTOM_H__
#define __CHUNK_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "chunk_custom_tiling_data.h"
#include "chunk_custom_tiling_key.h"

namespace NsChunkCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint16_t VECTOR_LENGTH = 256;
constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

class ChunkCustom {
public:
    __aicore__ inline ChunkCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y0, GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, ChunkCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm0;
    GlobalTensor<float> outputGm1;
    GlobalTensor<float> outputGm2;
    GlobalTensor<float> outputGm3;
    
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
};

__aicore__ inline void ChunkCustom::Init(GM_ADDR x, GM_ADDR y0, GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, ChunkCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * elementsPerCore;

    inputGm.SetGlobalBuffer((__gm__ float*)x + coreStart, elementsPerCore);
    outputGm0.SetGlobalBuffer((__gm__ float*)y0 + coreStart, elementsPerCore);
    outputGm1.SetGlobalBuffer((__gm__ float*)y1 + coreStart, elementsPerCore);
    outputGm2.SetGlobalBuffer((__gm__ float*)y2 + coreStart, elementsPerCore);
    outputGm3.SetGlobalBuffer((__gm__ float*)y3 + coreStart, elementsPerCore);

    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void ChunkCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

__aicore__ inline void ChunkCustom::CopyIn(uint32_t loopIdx)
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

__aicore__ inline void ChunkCustom::CopyOut(uint32_t loopIdx)
{
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    uint32_t offset = loopIdx * this->tileSize;
    uint32_t dataSize = this->tileSize * sizeof(float);
    if (dataSize % 32 == 0) {
        DataCopy(outputGm0[offset], outLocal, this->tileSize);
        DataCopy(outputGm1[offset], outLocal, this->tileSize);
        DataCopy(outputGm2[offset], outLocal, this->tileSize);
        DataCopy(outputGm3[offset], outLocal, this->tileSize);
    } else {
        DataCopyPad(outputGm0[offset], outLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
        DataCopyPad(outputGm1[offset], outLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
        DataCopyPad(outputGm2[offset], outLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
        DataCopyPad(outputGm3[offset], outLocal,
                    {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
    }
    outQueue.FreeTensor(outLocal);
}

__aicore__ inline void ChunkCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

    uint32_t vecLoops = this->tileSize / VL_FP32;

    __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregX;
        AscendC::MicroAPI::RegTensor<float> vregOut;
        AscendC::MicroAPI::MaskReg pMask;

        uint32_t sreg = this->tileSize;

        for (uint16_t j = 0; j < vecLoops; ++j) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);

            AscendC::MicroAPI::DataCopy(vregX, (__local_mem__ float*)src + j * VL_FP32);
            AscendC::MicroAPI::Duplicate(vregOut, vregX, pMask);
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + j * VL_FP32, vregOut, pMask);
        }
    }

    outQueue.EnQue<float>(outLocal);
    inQueue.FreeTensor(xLocal);
}

} // namespace NsChunkCustom
#endif // __CHUNK_CUSTOM_H__
