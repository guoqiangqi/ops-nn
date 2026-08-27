/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool_with_argmax_gather_base.h
 * \brief Shared helpers and parameter bridge for the arch35 gather(max-pool-with-argmax) kernel.
 *        Used by MaxPool3DWithArgmaxV2 (3D, NDIM=3) and MaxPoolWithArgmaxV3 (2D, NDIM=2).
 */

#ifndef MAX_POOL_WITH_ARGMAX_GATHER_BASE_H_
#define MAX_POOL_WITH_ARGMAX_GATHER_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"

using namespace AscendC;

constexpr int32_t MAX_POOL_GATHER_NDIM_2D = 2;
constexpr int32_t MAX_POOL_GATHER_NDIM_3D = 3;

template <typename T>
__aicore__ inline void CalMaxPoolGatherIndex2D(MicroAPI::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
}

template <typename T>
__aicore__ inline void CalMaxPoolGatherIndex3D(MicroAPI::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D, T num1D,
                                               T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> segScalarReg2;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num2D));
    AscendC::MicroAPI::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);

    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg2, preg);
}

template <typename T>
__aicore__ inline void CalMaxPoolGatherIndex4D(MicroAPI::RegTensor<T>& indexReg, T rate4D, T num3D, T rate3D, T num2D,
                                               T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> segScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segScalarReg3;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num3D));
    AscendC::MicroAPI::Div(segScalarReg3, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg3, T(num3D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg3, segScalarReg3, T(rate4D), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(num2D));
    AscendC::MicroAPI::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);

    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg3, preg);
}

template <typename T>
__aicore__ inline void SetMaxPoolNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
{
    // -inf
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

    if constexpr (std::is_same<T, float>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));
    } else if constexpr (std::is_same<T, half>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
    } else {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
    }
}

/*
 * \brief Parameters distilled from the operator-specific tiling data. For NDIM=2 callers the depth fields are
 *        left at their defaults (dInput=1, dKernel=1, dStride=1, dDilation=1, padFront=0, dOutputOuter/Inner/Tail=1,
 *        dOutput=1), which degenerates the 3D pipeline to 2D.
 */
namespace MaxPoolWithArgmaxGatherNameSpace {
struct MaxPoolWithArgmaxGatherParams {
    int64_t dInput = 1;
    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t dOutput = 1;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t dKernel = 1;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t dStride = 1;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t padFront = 0;
    int64_t padTop = 0;
    int64_t padLeft = 0;
    int64_t highAxisInner = 0;
    int64_t highAxisTail = 0;
    int64_t highAxisOuter = 0;
    int64_t dOutputInner = 1;
    int64_t dOutputTail = 1;
    int64_t dOutputOuter = 1;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t normalCoreProcessNum = 1;
    int64_t tailCoreProcessNum = 1;
    int64_t usedCoreNum = 1;
    int64_t inputBufferSize = 0;
    int64_t maxValueBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t dDilation = 1;
    int64_t hDilation = 1;
    int64_t wDilation = 1;
};
} // namespace MaxPoolWithArgmaxGatherNameSpace

#endif // MAX_POOL_WITH_ARGMAX_GATHER_BASE_H_
