/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNSORTED_SEGMENT_BASE_H
#define UNSORTED_SEGMENT_BASE_H

#include "kernel_operator.h"
#include "../inc/platform.h"

namespace UnsortedSegment {
using namespace AscendC;
using namespace platform;

template <typename T>
__aicore__ inline constexpr T GetDtypeMax()
{
    T dtypeMax = 0;
    if constexpr (IsSameType<T, int32_t>::value) {
        dtypeMax = INT32_MAX;
    } else if constexpr (IsSameType<T, int64_t>::value) {
        dtypeMax = INT64_MAX;
    } else if constexpr (IsSameType<T, uint32_t>::value) {
        dtypeMax = UINT32_MAX;
    } else if constexpr (IsSameType<T, uint64_t>::value) {
        dtypeMax = UINT64_MAX;
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        dtypeMax = BFLOAT16_MAX;
    } else if constexpr (IsSameType<T, half>::value) {
        dtypeMax = FLOAT16_MAX;
    } else if constexpr (IsSameType<T, float>::value) {
        dtypeMax = FLOAT32_MAX;
    }
    return dtypeMax;
}

// index assignment function
template <typename T>
struct SimtGatherMinValue {
    __simt_callee__ __aicore__ inline SimtGetMinValue()
    {}
    __simt_callee__ __aicore__ inline T operator()(T midResP, T xUbLocalRes)
    {
        return midResP < xUbLocalRes ? midResP : xUbLocalRes;
    }
};

// indexPut assignment function
template <typename T>
struct SimtComputeSegmentMin {
    __simt_callee__ __aicore__ inline SimtComputeSegmentMin()
    {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* outputGm, const uint64_t outputIndex, T value)
    {
        Simt::AtomicMin(outputGm + outputIndex, value);
    }
};

template <typename T>
struct SimtGetTypeValue {
    __simt_callee__ __aicore__ inline SimtGetTypeMaxValue()
    {}
    __simt_callee__ __aicore__ inline T operator()()
    {
        return GetDtypeMax<T>();
    }
};

template <typename T>
struct InitGmMax {
    __simt_callee__ __aicore__ inline InitGmMax()
    {}
    __simt_callee__ __aicore__ inline void operator()(GlobalTensor<T> yGmInit, uint64_t initCoreReal)
    {
        InitGlobalMemory(yGmInit, initCoreReal, GetDtypeMax<T>());
    }
};

template <typename T, typename D>
struct GetMin {
    __aicore__ inline GetMin()
    {}
    __aicore__ inline void operator()(LocalTensor<T>& yLocal, LocalTensor<T>& xLocal, D dstOffset, D srcOffset, D cols)
    {
        AscendC::Min(yLocal[dstOffset], yLocal[dstOffset], xLocal[srcOffset], cols);
    }
};

template <typename T>
struct SetAtomicMin {
    __aicore__ inline SetAtomicMin()
    {}
    __aicore__ inline void operator()()
    {
        SetAtomicMin<T>();
    }
};

}