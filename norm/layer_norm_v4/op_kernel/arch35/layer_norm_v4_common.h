/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_v4_common.h
 * \brief
 */

#ifndef LAYER_NORM_V4_COMMON_H
#define LAYER_NORM_V4_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace LayerNormV4 {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

constexpr static int64_t BLOCK_SIZE = 32;
constexpr static uint32_t FLOAT_BYTES = 4;
constexpr static int64_t MAX_STRIDE = 65535;
constexpr static int64_t DOUBLE_BUFFER = 2;
constexpr static int64_t LOOP_HIGH_SHIFT = 21;
constexpr static int64_t LOOP_STRIDE_HIGH_SHIFT = 40;
constexpr static uint32_t NUM_TWO = 2;
constexpr static float POS_INF = 3.40282366920938E+38;
constexpr static float zero = 0.0f;
constexpr static uint32_t VL_B32 = GetVecLen() / sizeof(float);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

constexpr static AscendC::MicroAPI::CastTrait castTraitB162B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitB322B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

/**
 * @brief Newton-Raphson rsqrt: rstdBuf[i] = 1/sqrt(rstdBuf[i] + epsilon).
 *        Handles +inf input (maps to 0) and 0 input (maps to POS_INF).
 *        Operates in-place on rstdBuf which holds variance values on entry
 *        and rstd values on exit.
 */
__aicore__ inline void CalculateRstdNewtonRaphsonVF(
    __local_mem__ float* rstdBuf, uint16_t currentANum, float epsilonVal)
{
    uint16_t aLoop = (currentANum + VL_B32 - 1) / VL_B32;
    __VEC_SCOPE__
    {
        RegTensor<float> var, one, r, y, s, t, scalar1, scalarInf, scalarZero, t1, t3, t4, rstd;
        MaskReg cmpRegZero, cmpRegInf, pregLoop;
        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        Duplicate(one, 1.0, pregMain);
        Duplicate(scalar1, float(0.5), pregMain);
        Duplicate(scalarInf, POS_INF, pregMain);
        Duplicate(scalarZero, zero, pregMain);
        uint32_t sreg0 = currentANum;
        for (uint16_t a = 0; a < aLoop; a++) {
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(t1, float(1.5), pregLoop);
            Duplicate(s, float(1.0), pregLoop);
            DataCopy(var, rstdBuf + a * VL_B32);
            Adds(var, var, epsilonVal, pregLoop);
            Div(r, one, var, pregLoop);
            Sqrt(y, r, pregLoop);
            Muls(t, var, float(-0.5), pregLoop);
            Mul(t, t, y, pregLoop);
            Mula(t1, t, y, pregLoop);
            Mul(rstd, y, t1, pregLoop);
            Muls(t3, var, float(-1.0), pregLoop);
            Mula(s, t3, r, pregLoop);
            Muls(t4, rstd, float(-1.0), pregLoop);
            Mula(r, t4, rstd, pregLoop);
            Mula(s, var, r, pregLoop);
            Mul(s, s, rstd, pregLoop);
            Mula(rstd, s, scalar1, pregLoop);
            CompareScalar(cmpRegZero, var, POS_INF, pregLoop);
            Select(rstd, scalarZero, rstd, cmpRegZero);
            CompareScalar(cmpRegInf, var, zero, pregLoop);
            Select(rstd, scalarInf, rstd, cmpRegInf);
            DataCopy(rstdBuf + a * VL_B32, rstd, pregLoop);
        }
    }
}

} // namespace LayerNormV4

#endif  // LAYER_NORM_V4_COMMON_H
