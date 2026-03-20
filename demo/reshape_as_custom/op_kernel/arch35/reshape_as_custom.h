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
 * \file reshape_as_custom.h
 * \brief
 */
#ifndef __RESHAPE_AS_CUSTOM_H__
#define __RESHAPE_AS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reshape_as_custom_tiling_data.h"
#include "reshape_as_custom_tiling_key.h"

namespace NsReshapeAsCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class ReshapeAsCustom {
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<float> selfGm;
    GlobalTensor<float> outputGm;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    static constexpr uint16_t VECTOR_LENGTH = 256;
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

public:
    __aicore__ inline ReshapeAsCustom() {}

    __aicore__ inline void Init(GM_ADDR self_tensor, GM_ADDR output, ReshapeAsCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);
};

__aicore__ inline void ReshapeAsCustom::Init(GM_ADDR self_tensor, GM_ADDR output, ReshapeAsCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * elementsPerCore;

    selfGm.SetGlobalBuffer((__gm__ float*)self_tensor + coreStart, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ float*)output + coreStart, elementsPerCore);

    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void ReshapeAsCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

__aicore__ inline void ReshapeAsCustom::CopyIn(uint32_t loopIdx)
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

__aicore__ inline void ReshapeAsCustom::CopyOut(uint32_t loopIdx)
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

__aicore__ inline void ReshapeAsCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> selfLocal = inQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

    // Calculate number of full vector loops and remaining elements
    uint32_t fullVecLoops = this->tileSize / VL_FP32;
    uint32_t remainingElems = this->tileSize % VL_FP32;

    __local_mem__ float* src = (__local_mem__ float*)selfLocal.GetPhyAddr();
    __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregSelf;
        AscendC::MicroAPI::MaskReg pMask;

        uint32_t sreg = this->tileSize;

        // Process full vector blocks
        for (uint16_t j = 0; j < fullVecLoops; ++j) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            AscendC::MicroAPI::DataCopy(vregSelf, (__local_mem__ float*)src + j * VL_FP32);
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + j * VL_FP32, vregSelf, pMask);
        }

        // Process remaining elements (tail)
        if (remainingElems > 0) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            AscendC::MicroAPI::DataCopy(vregSelf, (__local_mem__ float*)src + fullVecLoops * VL_FP32);
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + fullVecLoops * VL_FP32, vregSelf, pMask);
        }
    }

    outQueue.EnQue<float>(outLocal);
    inQueue.FreeTensor(selfLocal);
}

} // namespace NsReshapeAsCustom
#endif // RESHAPE_AS_CUSTOM_H
