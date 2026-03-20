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
 * \file sym_stride_custom.h
 * \brief
 */
#ifndef __SYM_STRIDE_CUSTOM_H__
#define __SYM_STRIDE_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sym_stride_custom_tiling_data.h"
#include "sym_stride_custom_tiling_key.h"

namespace NsSymStrideCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class SymStrideCustom {
public:
    __aicore__ inline SymStrideCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SymStrideCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void CopyOut();
    __aicore__ inline void Compute();

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<int64_t> outputGm;
    int64_t strideValue;
};

__aicore__ inline void SymStrideCustom::Init(GM_ADDR x, GM_ADDR y, SymStrideCustomTilingData* tilingData)
{
    this->strideValue = tilingData->strideValue;
    
    // Set output global buffer (single int64 value)
    outputGm.SetGlobalBuffer((__gm__ int64_t*)y, 1);
    
    // Init output queue for single int64 value (8 bytes)
    pipe.InitBuffer(outQueue, BUFFER_NUM, 8);
}

__aicore__ inline void SymStrideCustom::CopyIn()
{
    // No input data to copy for this scalar output operation
}

__aicore__ inline void SymStrideCustom::CopyOut()
{
    LocalTensor<int64_t> outLocal = outQueue.DeQue<int64_t>();
    // Use DataCopyPad for non-32-byte-aligned data (8 bytes for single int64)
    DataCopyPad(outputGm, outLocal, {1, static_cast<uint16_t>(1 * sizeof(int64_t)), 0, 0, 0});
    outQueue.FreeTensor(outLocal);
}

__aicore__ inline void SymStrideCustom::Compute()
{
    LocalTensor<int64_t> outLocal = outQueue.AllocTensor<int64_t>();
    
    __local_mem__ int64_t* dst = (__local_mem__ int64_t*)outLocal.GetPhyAddr();
    
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> vregOut;
        AscendC::MicroAPI::MaskReg pMask;
        
        uint32_t sreg = 1;
        pMask = AscendC::MicroAPI::UpdateMask<int64_t>(sreg);
        
        // Duplicate stride value to register
        AscendC::MicroAPI::Duplicate<int64_t>(vregOut, this->strideValue, pMask);
        
        // Store from register to UB
        AscendC::MicroAPI::DataCopy((__local_mem__ int64_t*)dst, vregOut, pMask);
    }
    
    outQueue.EnQue<int64_t>(outLocal);
}

__aicore__ inline void SymStrideCustom::Process()
{
    CopyIn();
    Compute();
    CopyOut();
}

} // namespace NsSymStrideCustom
#endif // __SYM_STRIDE_CUSTOM_H__
