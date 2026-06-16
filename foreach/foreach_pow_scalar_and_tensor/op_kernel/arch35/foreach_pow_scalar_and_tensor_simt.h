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
 * \file foreach_pow_scalar_and_tensor_simt.h
 * \brief SIMT kernel implementation for foreach_pow_scalar_and_tensor operator.
 *        Computes scalar ^ x_i[j] for each element in the tensor list.
 *        VF function iterates ALL tensors (per foreach_log reference pattern).
 */

#ifndef FOREACH_POW_SCALAR_AND_TENSOR_SIMT_H
#define FOREACH_POW_SCALAR_AND_TENSOR_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "foreach_pow_scalar_and_tensor_tiling_data.h"
#include "foreach_pow_scalar_and_tensor_tiling_key.h"

namespace NsForeachPowScalarAndTensor {

using namespace AscendC;

static constexpr uint32_t THREAD_NUM = 1024;

// ========== Helper: get tensor address from ListTensorDesc ==========

template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR tensorListPtr, int64_t idx)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + idx));
}

// ========== Pow compute dispatch (template specializations) ==========

template <typename T>
__simt_callee__ inline T ComputePow(float scalarF, int64_t scalarI, T xVal);

// float32 path: direct powf with special case handling
template <>
__simt_callee__ inline float ComputePow<float>(float scalarF, int64_t scalarI, float xVal)
{
    if (xVal == 0.0f) return 1.0f;
    if (scalarF == 1.0f) return 1.0f;
    return powf(scalarF, xVal);
}

// float16 path: promote to float32, compute, cast back
template <>
__simt_callee__ inline half ComputePow<half>(float scalarF, int64_t scalarI, half xVal)
{
    float xFloat = __half2float(xVal);
    if (xFloat == 0.0f) return __float2half(1.0f);
    if (scalarF == 1.0f) return __float2half(1.0f);
    float result = powf(scalarF, xFloat);
    return __float2half(result);
}

// bfloat16 path: promote to float32, compute, cast back
template <>
__simt_callee__ inline bfloat16_t ComputePow<bfloat16_t>(float scalarF, int64_t scalarI, bfloat16_t xVal)
{
    float xFloat = __bfloat162float(xVal);
    if (xFloat == 0.0f) return __float2bfloat16(1.0f);
    if (scalarF == 1.0f) return __float2bfloat16(1.0f);
    float result = powf(scalarF, xFloat);
    return __float2bfloat16(result);
}

// int32 path: integer fast power with modular arithmetic (mod 2^32)
template <>
__simt_callee__ inline int32_t ComputePow<int32_t>(float scalarF, int64_t scalarI, int32_t xVal)
{
    if (xVal < 0) {
        return 0;
    }
    if (xVal == 0) {
        return 1;
    }
    int64_t base = scalarI;
    int32_t exp = xVal;
    int64_t result = 1;
    int64_t mod = (int64_t)1 << 32;  // 2^32
    // Handle negative base: normalize to unsigned 32-bit range
    base = ((base % mod) + mod) % mod;
    while (exp > 0) {
        if (exp & 1) {
            result = (result * base) % mod;
        }
        base = (base * base) % mod;
        exp >>= 1;
    }
    // Convert unsigned 32-bit to signed int32 (two's complement)
    if (result >= ((int64_t)1 << 31)) {
        result -= mod;
    }
    return static_cast<int32_t>(result);
}

// ========== SIMT VF kernel: iterate ALL tensors ==========

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void OpForeachPowScalarAndTensorSimtKernel(
    int32_t tensorCount,
    float scalarValF,
    int64_t scalarValI,
    __gm__ int64_t* tensorDataCountList,
    GM_ADDR inputs,
    GM_ADDR outputs)
{
    // Iterate over ALL tensors (each core processes all tensors)
    for (int32_t t = 0; t < tensorCount; t++) {
        int64_t count = tensorDataCountList[t];
        if (count == 0) {
            continue;
        }

        // Get input/output GM addresses for current tensor
        __gm__ T* xData = SimtGetTensorAddr<T>(inputs, t);
        __gm__ T* yData = SimtGetTensorAddr<T>(outputs, t);

        // Grid-Stride loop over elements in current tensor
        uint64_t tid = static_cast<uint64_t>(blockIdx.x * blockDim.x + threadIdx.x);
        uint64_t stride = static_cast<uint64_t>(blockDim.x * gridDim.x);

        for (uint64_t idx = tid; idx < static_cast<uint64_t>(count); idx += stride) {
            T xVal = xData[idx];
            yData[idx] = ComputePow<T>(scalarValF, scalarValI, xVal);
        }
    }
}

// ========== Process entry function ==========

template <typename T>
__aicore__ inline void Process(
    GM_ADDR scalar, GM_ADDR inputs, GM_ADDR outputs,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 1. Get GM pointer to tiling data
    __gm__ const ForeachCommonTilingData* tilingGm =
        reinterpret_cast<__gm__ const ForeachCommonTilingData*>(tiling);

    // 2. Read tensorCount from tiling
    int32_t tensorCount = tilingGm->tensorCount;

    // 3. Get GM pointer to tensorDataCountList using offsetof
    __gm__ int64_t* tensorDataCountListGm = reinterpret_cast<__gm__ int64_t*>(
        reinterpret_cast<__gm__ char*>(
            const_cast<__gm__ ForeachCommonTilingData*>(tilingGm)) +
        offsetof(ForeachCommonTilingData, tensorDataCountList));

    // 4. Read scalar value
    float scalarValF = 0.0f;
    int64_t scalarValI = 0;
    if constexpr (std::is_same_v<T, int32_t>) {
        scalarValI = *reinterpret_cast<__gm__ int64_t*>(scalar);
    } else {
        scalarValF = *reinterpret_cast<__gm__ float*>(scalar);
    }

    // 5. Launch SIMT VF
    asc_vf_call<OpForeachPowScalarAndTensorSimtKernel<T>>(
        dim3(THREAD_NUM),
        tensorCount,
        scalarValF, scalarValI,
        tensorDataCountListGm,
        inputs, outputs);
}

} // namespace NsForeachPowScalarAndTensor

#endif // FOREACH_POW_SCALAR_AND_TENSOR_SIMT_H
