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
 * \file foreach_add_list_simt.h
 * \brief SIMT kernel implementation for ForeachAddList
 */
#ifndef FOREACH_ADD_LIST_SIMT_H
#define FOREACH_ADD_LIST_SIMT_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "foreach_add_list_tiling_data.h"
#include "foreach_add_list_tiling_key.h"

namespace NsForeachAddList {

using namespace AscendC;

__aicore__ inline uint32_t SelectThreadNum(uint64_t totalElements)
{
    if (totalElements < 1024) {
        return 512;
    }
    if (totalElements < 65536) {
        return 1024;
    }
    return 2048;
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(1024)
inline void AddSimt(uint64_t totalElements, __gm__ T* x1, __gm__ T* x2, __gm__ T* y)
{
    for (uint64_t index = static_cast<uint64_t>(Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx());
         index < totalElements;
         index += static_cast<uint64_t>(Simt::GetThreadNum() * Simt::GetBlockNum()))
    {
        y[index] = x1[index] + x2[index];
    }
}

template <typename T>
__aicore__ inline void ProcessTensorList(
    GM_ADDR inputs1, GM_ADDR inputs2, GM_ADDR outputs,
    const ForeachAddListTilingData* tilingData)
{
    uint64_t tensorNum = tilingData->tensorNum;
    
    ListTensorDesc inputList1(reinterpret_cast<__gm__ void*>(inputs1));
    ListTensorDesc inputList2(reinterpret_cast<__gm__ void*>(inputs2));
    ListTensorDesc outputList(reinterpret_cast<__gm__ void*>(outputs));
    
    for (uint64_t i = 0; i < tensorNum; i++) {
        __gm__ T* x1_gm = inputList1.GetDataPtr<T>(i);
        __gm__ T* x2_gm = inputList2.GetDataPtr<T>(i);
        __gm__ T* y_gm = outputList.GetDataPtr<T>(i);
        
        TensorDesc<T> desc;
        inputList1.GetDesc(desc, i);
        
        uint64_t totalElements = desc.GetTotalElements();
        
        if (totalElements > 0) {
            uint32_t threadNum = SelectThreadNum(totalElements);
            Simt::VF_CALL<AddSimt<T>>(Simt::Dim3(threadNum), totalElements, x1_gm, x2_gm, y_gm);
        }
    }
}

} // namespace NsForeachAddList

#endif // FOREACH_ADD_LIST_SIMT_H
