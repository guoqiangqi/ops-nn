/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_SILU_GRAD_COMPUTE_H_
#define ASCENDC_SILU_GRAD_COMPUTE_H_

#include "kernel_operator.h"

namespace SiluGrad {
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

// Quarter exponentials keep the negative tail representable until it is combined with dy.
// Both Exp arguments are nonpositive. factor = 1 + x * (1 - sigmoid(x)).
__simd_callee__ inline void PrepareSiluGrad(RegTensor<float>& factor, RegTensor<float>& denominator,
                                            RegTensor<float>& quarterExp, RegTensor<float>& x, MaskReg& mask)
{
    AscendC::Reg::Abs(denominator, x, mask);
    AscendC::Reg::Muls(denominator, denominator, -1.0f, mask);
    AscendC::Reg::Exp(denominator, denominator, mask);
    AscendC::Reg::Adds(denominator, denominator, 1.0f, mask);
    AscendC::Reg::Mins(quarterExp, x, 0.0f, mask);
    AscendC::Reg::Muls(quarterExp, quarterExp, 0.25f, mask);
    AscendC::Reg::Exp(quarterExp, quarterExp, mask);
    AscendC::Reg::Mul(factor, quarterExp, quarterExp, mask);
    AscendC::Reg::Mul(factor, factor, factor, mask);
    AscendC::Reg::Div(factor, factor, denominator, mask);
    AscendC::Reg::Muls(factor, factor, -1.0f, mask);
    AscendC::Reg::Adds(factor, factor, 1.0f, mask);
    AscendC::Reg::Mul(factor, factor, x, mask);
    AscendC::Reg::Adds(factor, factor, 1.0f, mask);
}

__simd_callee__ inline void MultiplySiluGrad(RegTensor<float>& dx, RegTensor<float>& dy, RegTensor<float>& factor,
                                             RegTensor<float>& denominator, RegTensor<float>& quarterExp, MaskReg& mask)
{
    // dy * a^2 and factor * a^2 / denominator are formed before the final product.
    // Dividing before that product avoids false overflow for large positive dy.
    AscendC::Reg::Mul(dx, dy, quarterExp, mask);
    AscendC::Reg::Mul(dx, dx, quarterExp, mask);
    AscendC::Reg::Mul(factor, factor, quarterExp, mask);
    AscendC::Reg::Mul(factor, factor, quarterExp, mask);
    AscendC::Reg::Div(factor, factor, denominator, mask);
    AscendC::Reg::Mul(dx, dx, factor, mask);
}

__simd_callee__ inline void ComputeSiluGrad(RegTensor<float>& dx, RegTensor<float>& dy, RegTensor<float>& x,
                                            MaskReg& mask)
{
    RegTensor<float> factor, denominator, quarterExp;
    PrepareSiluGrad(factor, denominator, quarterExp, x, mask);
    MultiplySiluGrad(dx, dy, factor, denominator, quarterExp, mask);
}
} // namespace SiluGrad
#endif // ASCENDC_SILU_GRAD_COMPUTE_H_
