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
 * \file flatten_simt.h
 * \brief SIMT kernel implementation for Flatten operator
 */

#ifndef FLATTEN_SIMT_H
#define FLATTEN_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "flatten_tiling_data.h"
#include "flatten_tiling_key.h"

namespace NsFlatten {

using namespace AscendC;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(2048) inline void OpFlattenSimt(uint64_t totalElements, __gm__ T* x, __gm__ T* y)
{
    for (uint64_t index = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum() + AscendC::Simt::GetThreadIdx());
         index < totalElements;
         index += (AscendC::Simt::GetThreadNum() * AscendC::Simt::GetBlockNum()))
    {
        y[index] = x[index];
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const FlattenTilingData* tilingData)
{
    uint64_t totalElements = tilingData->totalElements;
    __gm__ T* x_gm = (__gm__ T*)x;
    __gm__ T* y_gm = (__gm__ T*)y;
    AscendC::Simt::VF_CALL<OpFlattenSimt<T>>(AscendC::Simt::Dim3(2048), totalElements, x_gm, y_gm);
}

}

#endif