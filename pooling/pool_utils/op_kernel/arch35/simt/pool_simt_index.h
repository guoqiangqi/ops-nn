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
 * \file pool_simt_index.h
 * \brief 池化 SIMT kernel 共用的索引换算、池化窗口边界与最大值更新接口。
 */

#ifndef POOL_UTILS_ARCH35_SIMT_POOL_SIMT_INDEX_H_
#define POOL_UTILS_ARCH35_SIMT_POOL_SIMT_INDEX_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace PoolUtils {
namespace Simt {

enum MaxSelectPolicy : int64_t {
    MAX_SELECT_NAN_PROPAGATE = 0,
    MAX_SELECT_NAN_IGNORE = 1,
};

template <typename OFFSET_T>
using DivT = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

template <typename VALUE_T, typename PROCESS_T, int64_t Policy>
__simt_callee__ __aicore__ inline void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal,
                                                   PROCESS_T* maxIdx)
{
    if constexpr (Policy == MAX_SELECT_NAN_PROPAGATE) {
        if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
            *maxIdx = idxOffset;
            *maxVal = val;
        }
    } else {
        if (!isnan(static_cast<float>(val)) &&
            ((*maxIdx < static_cast<PROCESS_T>(0)) || static_cast<VALUE_T>(val) > *maxVal)) {
            *maxIdx = idxOffset;
            *maxVal = val;
        }
    }
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T FloorDivMul(OFFSET_T numerator, OFFSET_T mulFactor,
                                                              DIV_T divisorMagic, DIV_T divisorShift)
{
    return static_cast<OFFSET_T>(AscendC::Simt::UintDiv<DIV_T>(static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor),
                                                      divisorMagic, divisorShift));
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T CeilDivMul(OFFSET_T numerator, OFFSET_T mulFactor,
                                                             OFFSET_T ceilAddend, DIV_T divisorMagic,
                                                             DIV_T divisorShift)
{
    return static_cast<OFFSET_T>(AscendC::Simt::UintDiv<DIV_T>(
        static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor) + static_cast<DIV_T>(ceilAddend), divisorMagic,
        divisorShift));
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T StartIndexIn2Out(OFFSET_T inIdx, OFFSET_T osize, DIV_T magicIsize,
                                                                   DIV_T shiftIsize)
{
    return FloorDivMul<OFFSET_T, DIV_T>(inIdx, osize, magicIsize, shiftIsize);
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T EndIndexIn2Out(OFFSET_T inIdx, OFFSET_T isize, OFFSET_T osize,
                                                                 DIV_T magicIsize, DIV_T shiftIsize)
{
    return CeilDivMul<OFFSET_T, DIV_T>(inIdx + 1, osize, isize - 1, magicIsize, shiftIsize);
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T StartIndexOut2In(OFFSET_T outIdx, OFFSET_T isize, DIV_T magicOsize,
                                                                   DIV_T shiftOsize)
{
    return FloorDivMul<OFFSET_T, DIV_T>(outIdx, isize, magicOsize, shiftOsize);
}

template <typename OFFSET_T, typename DIV_T>
__simt_callee__ __aicore__ inline static OFFSET_T EndIndexOut2In(OFFSET_T outIdx, OFFSET_T osize, OFFSET_T isize,
                                                                 DIV_T magicOsize, DIV_T shiftOsize)
{
    return CeilDivMul<OFFSET_T, DIV_T>(outIdx + 1, isize, osize - 1, magicOsize, shiftOsize);
}

template <typename OFFSET_T>
__simt_callee__ __aicore__ inline static OFFSET_T PStart(int64_t size, int64_t pad, int64_t kernel, int64_t dilation,
                                                         OFFSET_T magicStride, OFFSET_T shiftStride)
{
    if (size + pad < ((kernel - 1) * dilation + 1)) {
        return 0;
    } else {
        using DIV_T = DivT<OFFSET_T>;
        OFFSET_T phStart = size + pad - ((kernel - 1) * dilation + 1);
        phStart = AscendC::Simt::UintDiv<DIV_T>(phStart, magicStride, shiftStride);
        phStart += 1;
        return phStart;
    }
}

template <typename OFFSET_T>
__simt_callee__ __aicore__ inline static OFFSET_T PEnd(int64_t size, int64_t pad, int64_t poolSize,
                                                       OFFSET_T magicStride, OFFSET_T shiftStride)
{
    using DIV_T = DivT<OFFSET_T>;
    OFFSET_T pEnd = size + pad;
    pEnd = AscendC::Simt::UintDiv<DIV_T>(pEnd, magicStride, shiftStride);
    pEnd += 1;
    return (pEnd > poolSize) ? static_cast<OFFSET_T>(poolSize) : pEnd;
}

} // namespace Simt
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_SIMT_POOL_SIMT_INDEX_H_
