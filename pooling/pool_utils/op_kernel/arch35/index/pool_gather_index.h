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
 * \file pool_gather_index.h
 * \brief GenerateGatherIndex2D/3D/4D for pooling gradient and argmax operators
 *
 * Merges the former GenGatherIndex* (from maxpool_argmax_base_common.h) and
 * CalGatherIndex* (from pool_cal_gather_index_common.h) which were functionally
 * identical __aicore__ implementations. The __simd_callee__ VF variants are
 * kept separate due to different calling convention.
 */
#ifndef POOL_GATHER_INDEX_H_
#define POOL_GATHER_INDEX_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Generate 2D gather index: decompose linear index into 2D segment + remainder
 * \tparam T Index type (int32_t etc.)
 * \param indexReg Output register holding computed indices
 * \param rate2D Stride for the 2nd dimension
 * \param num1D Number of elements per 1st-dimension segment
 * \param rate1D Stride for the 1st dimension (default 1)
 */
template <typename T>
__aicore__ inline void GenerateGatherIndex2D(Reg::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segmentScalarReg, tmpReg, constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segmentScalarReg, segmentScalarReg, T(rate2D), preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg, preg);
}

/*!
 * \brief GenerateGatherIndex2D variant for simd_callee (VF) context
 */
template <typename T>
__simd_callee__ inline void GenerateGatherIndex2DVF(Reg::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    Reg::Arange(indexReg, 0);
    Reg::RegTensor<T> segmentScalarReg;
    Reg::RegTensor<T> tmpReg;
    Reg::RegTensor<T> constReg;
    Reg::MaskReg preg = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::Duplicate(constReg, T(num1D));
    Reg::Div(segmentScalarReg, indexReg, constReg, preg);
    Reg::Muls(tmpReg, segmentScalarReg, T(num1D), preg);
    Reg::Sub(indexReg, indexReg, tmpReg, preg);
    Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    Reg::Muls(segmentScalarReg, segmentScalarReg, T(rate2D), preg);

    Reg::Add(indexReg, indexReg, segmentScalarReg, preg);
}

/*!
 * \brief Generate 3D gather index: decompose linear index into 3D segments
 * \tparam T Index type
 * \param indexReg Output register
 * \param rate3D Stride for the 3rd dimension
 * \param num2D Number of elements per 2D segment
 * \param rate2D Stride for the 2nd dimension
 * \param num1D Number of elements per 1st-dimension segment
 * \param rate1D Stride for the 1st dimension (default 1)
 */
template <typename T>
__aicore__ inline void GenerateGatherIndex3D(Reg::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D, T num1D,
                                             T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segmentScalarReg, segmentScalarReg2, tmpReg, constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num2D));
    AscendC::Reg::Div(segmentScalarReg2, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg2, T(num2D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segmentScalarReg2, segmentScalarReg2, T(rate3D), preg);
    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segmentScalarReg, segmentScalarReg, T(rate2D), preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg, preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg2, preg);
}

/*!
 * \brief GenerateGatherIndex3D variant for simd_callee (VF) context
 */
template <typename T>
__simd_callee__ inline void GenerateGatherIndex3DVF(Reg::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D,
                                                    T num1D, T rate1D = 1)
{
    Reg::Arange(indexReg, 0);
    Reg::RegTensor<T> segmentScalarReg;
    Reg::RegTensor<T> segmentScalarReg2;
    Reg::RegTensor<T> tmpReg;
    Reg::RegTensor<T> constReg;
    Reg::MaskReg preg = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::Duplicate(constReg, T(num2D));
    Reg::Div(segmentScalarReg2, indexReg, constReg, preg);
    Reg::Muls(tmpReg, segmentScalarReg2, T(num2D), preg);
    Reg::Sub(indexReg, indexReg, tmpReg, preg);
    Reg::Muls(segmentScalarReg2, segmentScalarReg2, T(rate3D), preg);

    Reg::Duplicate(constReg, T(num1D));
    Reg::Div(segmentScalarReg, indexReg, constReg, preg);
    Reg::Muls(tmpReg, segmentScalarReg, T(num1D), preg);
    Reg::Sub(indexReg, indexReg, tmpReg, preg);
    Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    Reg::Muls(segmentScalarReg, segmentScalarReg, T(rate2D), preg);

    Reg::Add(indexReg, indexReg, segmentScalarReg, preg);
    Reg::Add(indexReg, indexReg, segmentScalarReg2, preg);
}

/*!
 * \brief Generate 4D gather index: decompose linear index into 4D segments
 * \tparam T Index type
 * \param indexReg Output register
 * \param rate4D Stride for the 4th dimension
 * \param num3D Number of elements per 3D segment
 * \param rate3D Stride for the 3rd dimension
 * \param num2D Number of elements per 2D segment
 * \param rate2D Stride for the 2nd dimension
 * \param num1D Number of elements per 1st-dimension segment
 * \param rate1D Stride for the 1st dimension (default 1)
 */
template <typename T>
__aicore__ inline void GenerateGatherIndex4D(Reg::RegTensor<T>& indexReg, T rate4D, T num3D, T rate3D, T num2D,
                                             T rate2D, T num1D, T rate1D = 1)
{
    AscendC::Reg::Arange(indexReg, 0);
    AscendC::Reg::RegTensor<T> segmentScalarReg, segmentScalarReg2, segmentScalarReg3, tmpReg, constReg;
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(constReg, T(num3D));
    AscendC::Reg::Div(segmentScalarReg3, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg3, T(num3D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segmentScalarReg3, segmentScalarReg3, T(rate4D), preg);
    AscendC::Reg::Duplicate(constReg, T(num2D));
    AscendC::Reg::Div(segmentScalarReg2, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg2, T(num2D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(segmentScalarReg2, segmentScalarReg2, T(rate3D), preg);
    AscendC::Reg::Duplicate(constReg, T(num1D));
    AscendC::Reg::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::Reg::Muls(tmpReg, segmentScalarReg, T(num1D), preg);
    AscendC::Reg::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::Reg::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::Reg::Muls(segmentScalarReg, segmentScalarReg, T(rate2D), preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg, preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg2, preg);
    AscendC::Reg::Add(indexReg, indexReg, segmentScalarReg3, preg);
}

} // namespace PoolCommon

#endif // POOL_GATHER_INDEX_H_
