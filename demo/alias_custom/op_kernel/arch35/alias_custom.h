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
 * \file alias_custom.h
 * \brief
 */
#ifndef __ALIAS_CUSTOM_H__
#define __ALIAS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "alias_custom_tiling_data.h"
#include "alias_custom_tiling_key.h"

namespace NsAliasCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class AliasCustom {
private:
    // Pipe和队列声明
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueue;
    
    // GM Tensor声明
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    
    // Tiling参数
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    static constexpr uint16_t VECTOR_LENGTH = 256;
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

public:
    __aicore__ inline AliasCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, AliasCustomTilingData* tilingData)
    {
        this->elementsPerCore = tilingData->elementsPerCore;
        this->tileSize = tilingData->tileSize;
        this->innerLoops = tilingData->innerLoops;

        uint32_t blockIdx = GetBlockIdx();
        uint32_t coreStart = blockIdx * elementsPerCore;

        inputGm.SetGlobalBuffer((__gm__ float*)x + coreStart, elementsPerCore);
        outputGm.SetGlobalBuffer((__gm__ float*)y + coreStart, elementsPerCore);

        pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
        pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->innerLoops; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);
};

__aicore__ inline void AliasCustom::CopyIn(uint32_t loopIdx)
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

__aicore__ inline void AliasCustom::CopyOut(uint32_t loopIdx)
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

__aicore__ inline void AliasCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

    uint32_t vecLoops = this->tileSize / VL_FP32;

    __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregX;
        AscendC::MicroAPI::RegTensor<float> vregZero;
        AscendC::MicroAPI::RegTensor<float> vregOut;
        AscendC::MicroAPI::MaskReg pMask;

        uint32_t sreg = this->tileSize;

        for (uint16_t j = 0; j < vecLoops; ++j) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);

            AscendC::MicroAPI::DataCopy(vregX, (__local_mem__ float*)src + j * VL_FP32);
            // alias operation: out = x (using Add with zero to copy data)
            AscendC::MicroAPI::Duplicate(vregZero, 0.0f, pMask);
            AscendC::MicroAPI::Add<float>(vregOut, vregX, vregZero, pMask);
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + j * VL_FP32, vregOut, pMask);
        }
    }

    outQueue.EnQue<float>(outLocal);
    inQueue.FreeTensor(xLocal);
}

} // namespace NsAliasCustom
#endif // ALIAS_CUSTOM_H__