/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACT_ULQ_CLAMP_MIN_GRAD_PRECISION_H_
#define ACT_ULQ_CLAMP_MIN_GRAD_PRECISION_H_

#include "kernel_operator.h"

namespace NsActULQClampMinGrad::Precision {
using namespace AscendC::Reg;

// Retain IEEE NaN/Inf in the leading value. Only the rounding correction
// is cleared when an error-free transform cannot produce a finite residual.
__simd_callee__ inline void FiniteResidual(RegTensor<float>& value, MaskReg& mask)
{
    RegTensor<float> magnitude, zero;
    MaskReg finite;
    Abs(magnitude, value, mask);
    CompareScalar<float, AscendC::CMPMODE::LE>(finite, magnitude, 0x1.fffffep127f, mask);
    Duplicate(zero, 0.0f, mask);
    Select(value, value, zero, finite);
}

__simd_callee__ inline void TwoSum(RegTensor<float>& hi, RegTensor<float>& lo,
                                  RegTensor<float>& a, RegTensor<float>& b, MaskReg& mask)
{
    RegTensor<float> sum, back, error, temp;
    Add(sum, a, b, mask);
    Sub(back, sum, a, mask);
    Sub(temp, sum, back, mask);
    Sub(error, a, temp, mask);
    Sub(temp, b, back, mask);
    Add(error, error, temp, mask);
    FiniteResidual(error, mask);
    Move(hi, sum, mask);
    Move(lo, error, mask);
}

__simd_callee__ inline void AddPair(RegTensor<float>& hi, RegTensor<float>& lo,
                                   RegTensor<float>& rhsHi, RegTensor<float>& rhsLo, MaskReg& mask)
{
    RegTensor<float> sum, error, correction;
    TwoSum(sum, error, hi, rhsHi, mask);
    Add(correction, lo, rhsLo, mask);
    Add(correction, correction, error, mask);
    TwoSum(hi, lo, sum, correction, mask);
}

// Recover both the coefficient-addition error and the multiplication error.
// FMA computes the residual without rounding the product a second time.
__simd_callee__ inline void WeightedValue(RegTensor<float>& hi, RegTensor<float>& lo,
                                         RegTensor<float>& y, RegTensor<float>& maskValue,
                                         RegTensor<float>& loss, MaskReg& mask)
{
    RegTensor<float> magnitude, coefficient, coefficientLow;
    Abs(magnitude, maskValue, mask);
    TwoSum(coefficient, coefficientLow, loss, magnitude, mask);
    Mul(hi, y, coefficient, mask);
    Muls(lo, hi, -1.0f, mask);
    MulAddDst(lo, y, coefficient, mask);
    MulAddDst(lo, y, coefficientLow, mask);
    FiniteResidual(lo, mask);
}

// All register-gather indices are within [0, 63]. Carry the low part through
// every tree level rather than rounding each partial sum to one float.
__simd_callee__ inline void ReducePair(RegTensor<float>& hi, RegTensor<float>& lo, MaskReg& full)
{
    RegTensor<uint32_t> even, odd;
    RegTensor<float> rhsHi, rhsLo;
    Arange((RegTensor<int32_t>&)even, static_cast<int32_t>(0));
    ShiftLefts(even, even, static_cast<int16_t>(1), full);
    Duplicate(odd, static_cast<uint32_t>(63), full);
    And(even, even, odd, full);
    Adds(odd, even, static_cast<uint32_t>(1), full);
#pragma unroll
    for (uint16_t level = 0; level < 6; ++level) {
        uint32_t active = 64 >> (level + 1);
        MaskReg mask = UpdateMask<float>(active);
        Gather(rhsHi, hi, odd);
        Gather(rhsLo, lo, odd);
        Gather(hi, hi, even);
        Gather(lo, lo, even);
        AddPair(hi, lo, rhsHi, rhsLo, mask);
    }
}
} // namespace NsActULQClampMinGrad::Precision
#endif // ACT_ULQ_CLAMP_MIN_GRAD_PRECISION_H_
