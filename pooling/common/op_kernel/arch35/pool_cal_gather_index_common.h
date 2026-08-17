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
 * \file pool_cal_gather_index_common.h
 * \brief Common CalGatterIndex2D/3D/4D functions for pooling gradient and argmax operators
 */
#ifndef POOL_CAL_GATHER_INDEX_COMMON_H_
#define POOL_CAL_GATHER_INDEX_COMMON_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

template <typename T>
__aicore__ inline void CalGatterIndex2D(MicroAPI::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg, tmpReg, constReg;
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
__aicore__ inline void CalGatterIndex3D(MicroAPI::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D, T num1D,
                                        T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg, segScalarReg2, tmpReg, constReg;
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
__aicore__ inline void CalGatterIndex4D(MicroAPI::RegTensor<T>& indexReg, T rate4D, T num3D, T rate3D, T num2D,
                                        T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg, segScalarReg2, segScalarReg3, tmpReg, constReg;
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

} // namespace PoolCommon

#endif // POOL_CAL_GATHER_INDEX_COMMON_H_
