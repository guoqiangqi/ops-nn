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
 * \file max_pool_3d_gather_index.h
 * \brief MaxPool 3D 系列算子 gather 模板共用的多维索引生成接口。
 */

#ifndef POOL_UTILS_ARCH35_INDEX_MAX_POOL_3D_GATHER_INDEX_H_
#define POOL_UTILS_ARCH35_INDEX_MAX_POOL_3D_GATHER_INDEX_H_

#include "kernel_operator.h"

namespace PoolUtils {
namespace Index {

template <typename T>
__aicore__ inline void CalGatterIndex2D(AscendC::Reg::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segScalarReg;
    AscendC::Reg::RegTensor<T> tmpReg;
    AscendC::Reg::RegTensor<T> constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segScalarReg, segScalarReg, T(rate2D), preg);
    AscendC::Reg::Add(indexReg, indexReg, segScalarReg, preg);
}

template <typename T>
__aicore__ inline void CalGatterIndex3D(AscendC::Reg::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D, T num1D,
                                        T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segScalarReg;
    AscendC::Reg::RegTensor<T> segScalarReg2;
    AscendC::Reg::RegTensor<T> tmpReg;
    AscendC::Reg::RegTensor<T> constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num2D));
    AscendC::Reg::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);

    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segScalarReg, segScalarReg, T(rate2D), preg);

    AscendC::Reg::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::Reg::Add(indexReg, indexReg, segScalarReg2, preg);
}

template <typename T>
__aicore__ inline void CalGatterIndex4D(AscendC::Reg::RegTensor<T>& indexReg, T rate4D, T num3D, T rate3D, T num2D,
                                        T rate2D, T num1D, T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segScalarReg;
    AscendC::Reg::RegTensor<T> segScalarReg2;
    AscendC::Reg::RegTensor<T> segScalarReg3;
    AscendC::Reg::RegTensor<T> tmpReg;
    AscendC::Reg::RegTensor<T> constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num3D));
    AscendC::Reg::Div(segScalarReg3, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg3, T(num3D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segScalarReg3, segScalarReg3, T(rate4D), preg);

    AscendC::Reg::Duplicate(constReg, T(num2D));
    AscendC::Reg::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);

    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segScalarReg, segScalarReg, T(rate2D), preg);

    AscendC::Reg::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::Reg::Add(indexReg, indexReg, segScalarReg2, preg);
    AscendC::Reg::Add(indexReg, indexReg, segScalarReg3, preg);
}

} // namespace Index
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_INDEX_MAX_POOL_3D_GATHER_INDEX_H_
