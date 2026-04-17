/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file diag_simt.h
 * \brief SIMT kernel implementation for Diag operator
 */

#ifndef DIAG_SIMT_H
#define DIAG_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "diag_tiling_data.h"
#include "diag_tiling_key.h"

namespace NsDiag {

using namespace AscendC;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void InitZeroSimt(uint64_t totalElements, __gm__ T* y)
{
    for (uint64_t index = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum() + AscendC::Simt::GetThreadIdx());
         index < totalElements;
         index += (AscendC::Simt::GetThreadNum() * AscendC::Simt::GetBlockNum()))
    {
        y[index] = static_cast<T>(0);
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void DiagCopySimt(uint64_t diagLen, uint64_t stridePlusOne, __gm__ T* x, __gm__ T* y)
{
    for (uint64_t i = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum() + AscendC::Simt::GetThreadIdx());
         i < diagLen;
         i += (AscendC::Simt::GetThreadNum() * AscendC::Simt::GetBlockNum()))
    {
        uint64_t diagIndex = i * stridePlusOne;
        y[diagIndex] = x[i];
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const DiagTilingData* tilingData)
{
    uint64_t diagLen = tilingData->diagLen;
    uint64_t totalElements = tilingData->totalElements;
    uint64_t stridePlusOne = diagLen + 1;
    
    __gm__ T* y_gm = (__gm__ T*)y;
    __gm__ T* x_gm = (__gm__ T*)x;
    
    AscendC::Simt::VF_CALL<InitZeroSimt<T>>(AscendC::Simt::Dim3(1024), totalElements, y_gm);
    
    AscendC::Simt::VF_CALL<DiagCopySimt<T>>(AscendC::Simt::Dim3(512), diagLen, stridePlusOne, x_gm, y_gm);
}

}

#endif