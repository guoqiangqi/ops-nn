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
 * \file foreach_abs_simt.h
 * \brief SIMT kernel implementation for ForeachAbs operator
 */

#ifndef FOREACH_ABS_SIMT_H
#define FOREACH_ABS_SIMT_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "foreach_abs_tiling_data.h"
#include "foreach_abs_tiling_key.h"

namespace NsForeachAbs {

using namespace AscendC;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void AbsSimt(uint64_t totalElements, __gm__ T* x, __gm__ T* y)
{
    for (uint64_t index = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum() + AscendC::Simt::GetThreadIdx());
         index < totalElements;
         index += (AscendC::Simt::GetThreadNum() * AscendC::Simt::GetBlockNum()))
    {
        T val = x[index];
        y[index] = val < static_cast<T>(0) ? -val : val;
    }
}

template <typename T>
__aicore__ inline void ProcessTensorList(GM_ADDR inputs, GM_ADDR outputs, const ForeachAbsTilingData* tilingData)
{
    uint64_t tensorNum = tilingData->tensorNum;
    
    ListTensorDesc inputList(reinterpret_cast<__gm__ void*>(inputs));
    ListTensorDesc outputList(reinterpret_cast<__gm__ void*>(outputs));
    
    for (uint64_t i = 0; i < tensorNum; i++) {
        __gm__ T* x_gm = inputList.GetDataPtr<T>(i);
        __gm__ T* y_gm = outputList.GetDataPtr<T>(i);
        
        TensorDesc<T> desc;
        inputList.GetDesc(desc, i);
        
        uint64_t totalElements = 1;
        for (uint32_t d = 0; d < desc.GetDimNum(); d++) {
            totalElements *= desc.GetShape(d);
        }
        
        if (totalElements > 0) {
            AscendC::Simt::VF_CALL<AbsSimt<T>>(AscendC::Simt::Dim3(1024), totalElements, x_gm, y_gm);
        }
    }
}

}

#endif