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
 * \file add_rms_norm_quant_regbase_common.h
 * \brief
 */
#ifndef ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_
#define ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"

namespace AddRmsNormQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using RmsNorm::castTraitFp322Fp8;
using RmsNorm::castTraitFp322Hifp8;
using RmsNorm::CopyInX;
using RmsNorm::CopyOutX;
using RmsNorm::CopyOutY;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;
using RmsNorm::YCopyOutImpl;

constexpr int32_t CONST_FACTOR_2 = 2;
constexpr uint32_t SUM_COUNT = 2;

constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / sizeof(float));
constexpr uint64_t UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr uint64_t ALIGN_512_FACTOR = 512;
constexpr uint64_t ALIGN_32_FACTOR = UB_BLOCK_SIZE;
constexpr uint64_t BLOCK_SIZE = UB_BLOCK_SIZE;
constexpr uint64_t B32_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(float);
constexpr uint64_t B8_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(int8_t);
// NormCommon::ReduceSumRstd 以 2 个 fp32 vreg 为一个 repeat（见 norm_common/op_kernel/
// reduce_common_regbase.h 中 remainRepeats / masterRepeats 的算法），reduceBuf 定长须同口径
constexpr uint64_t REDUCE_VREG_PER_REPEAT = 2;

__simd_callee__ inline void QuantDiv(RegTensor<float>& dst, RegTensor<float>& numerator, RegTensor<float>& denominator,
                                     MaskReg& mask)
{
    RegTensor<float> numeratorAbs, denominatorAbs, minNormal;
    RegTensor<float> numeratorScaled, denominatorScaled, numeratorSafe, denominatorSafe;
    MaskReg numeratorSmall, denominatorSmall, eitherSmall;
    Duplicate(minNormal, 0x1p-126f, mask);
    Abs(numeratorAbs, numerator, mask);
    Abs(denominatorAbs, denominator, mask);
    Compare<float, CMPMODE::LT>(numeratorSmall, numeratorAbs, minNormal, mask);
    Compare<float, CMPMODE::LT>(denominatorSmall, denominatorAbs, minNormal, mask);
    Or(eitherSmall, numeratorSmall, denominatorSmall, mask);
    // Scale both operands exactly so nonzero subnormals reach the normal range.
    // Overflow of the other operand only occurs when the original quotient
    // already overflows or underflows FP32. Normal input pairs stay unchanged.
    Muls(numeratorScaled, numerator, 0x1p24f, eitherSmall);
    Muls(denominatorScaled, denominator, 0x1p24f, eitherSmall);
    Select(numeratorSafe, numeratorScaled, numerator, eitherSmall);
    Select(denominatorSafe, denominatorScaled, denominator, eitherSmall);
    Div(dst, numeratorSafe, denominatorSafe, mask);
}

constexpr AscendC::Reg::CastTrait castTraitF162F32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::Reg::CastTrait castTraitFp322Int32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitInt322Fp32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp322Fp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp162Int8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

} // namespace AddRmsNormQuant

// VF 定义依赖上方声明的 CastTrait 常量与 using 声明
#include "vf/add_rms_norm_quant_vf.h"

namespace AddRmsNormQuant {

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
__aicore__ inline void SetQuantGlobalBuffers(
    GlobalTensor<T_X>& x1Gm, GlobalTensor<T_X>& x2Gm, GlobalTensor<T_X>& gammaGm, GlobalTensor<T_X>& betaGm,
    GlobalTensor<T_SCALES>& scales1Gm, GlobalTensor<T_SCALES>& scales2Gm, GlobalTensor<T_ZEROPOINTS>& zeroPoints1Gm,
    GlobalTensor<T_ZEROPOINTS>& zeroPoints2Gm, GlobalTensor<T_Y>& y1Gm, GlobalTensor<T_Y>& y2Gm, GlobalTensor<T_X>& xGm,
    GlobalTensor<T_X>& resOutGm, GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2,
    GM_ADDR zeroPoints1, GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out,
    uint64_t blockIdx, uint64_t mPerCore, uint64_t mCore, uint64_t numN)
{
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);

    uint64_t gmOffset = blockIdx * mPerCore * numN;
    uint64_t gmLen = mCore * numN;
    x1Gm.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset, gmLen);
    x2Gm.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
    gammaGm.SetGlobalBuffer((__gm__ T_X*)gamma, numN);
    if constexpr (HAS_BETA) {
        betaGm.SetGlobalBuffer((__gm__ T_X*)beta, numN);
    }
    scales1Gm.SetGlobalBuffer((__gm__ T_SCALES*)scales1, numN);
    y1Gm.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset, gmLen);
    y2Gm.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset, gmLen);
    xGm.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
    if constexpr (HAS_RESOUT) {
        resOutGm.SetGlobalBuffer((__gm__ T_X*)res_out + gmOffset, gmLen);
    }
    if constexpr (HAS_SCALE2) {
        scales2Gm.SetGlobalBuffer((__gm__ T_SCALES*)scales2, numN);
    }
    if constexpr (HAS_ZEROPOINTS1) {
        zeroPoints1Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints1, numN);
    }
    if constexpr (HAS_ZEROPOINTS2) {
        zeroPoints2Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints2, numN);
    }
}

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY,
          bool ALLOC_XOUT_FP32 = true>
__aicore__ inline void InitQuantPipeBuffers(
    TPipe* pipe, TQue<QuePosition::VECIN, 1>& inQueueX1, TQue<QuePosition::VECIN, 1>& inQueueX2,
    TQue<QuePosition::VECOUT, 1>& outQueueX, TQue<QuePosition::VECIN, 1>& inQueueGamma,
    TQue<QuePosition::VECIN, 1>& inQueueBeta, TQue<QuePosition::VECIN, 1>& inQueueScales1,
    TQue<QuePosition::VECIN, 1>& inQueueScales2, TQue<QuePosition::VECIN, 1>& inQueueZeroPoints1,
    TQue<QuePosition::VECIN, 1>& inQueueZeroPoints2, TQue<QuePosition::VECOUT, 1>& outQueueY1,
    TQue<QuePosition::VECOUT, 1>& outQueueY2, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    TBuf<TPosition::VECCALC>& rstdBuf, TBuf<TPosition::VECCALC>& xOutFp32Buf, TBuf<TPosition::VECCALC>& reduceBuf,
    uint64_t baseNReduceAlign, uint64_t baseNDtypeAlign, uint64_t baseNB8Align, uint64_t baseN, uint64_t reduceBufAlign)
{
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);
    constexpr bool HAS_Y2 = (HAS_SCALE2 || HAS_ZEROPOINTS2);

    uint64_t ubFactorQuant = CeilAlign(baseN, BLOCK_SIZE / sizeof(T_SCALES));
    uint64_t ubFactorRstd = B32_BLOCK_NUM;
    pipe->InitBuffer(inQueueX1, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(inQueueX2, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(outQueueX, 1, baseNReduceAlign * sizeof(T_X));
    if constexpr (ALLOC_XOUT_FP32) {
        pipe->InitBuffer(xOutFp32Buf, baseNReduceAlign * sizeof(float));
    }
    pipe->InitBuffer(inQueueGamma, 1, baseNDtypeAlign * sizeof(T_X));
    if constexpr (HAS_BETA) {
        pipe->InitBuffer(inQueueBeta, 1, baseNDtypeAlign * sizeof(T_X));
    }
    pipe->InitBuffer(inQueueScales1, 1, ubFactorQuant * sizeof(T_SCALES));
    pipe->InitBuffer(outQueueY1, 1, baseNB8Align * sizeof(T_Y));
    if constexpr (HAS_SCALE2) {
        pipe->InitBuffer(inQueueScales2, 1, ubFactorQuant * sizeof(T_SCALES));
    }
    if constexpr (HAS_ZEROPOINTS1) {
        pipe->InitBuffer(inQueueZeroPoints1, 1, ubFactorQuant * sizeof(T_ZEROPOINTS));
    }
    if constexpr (HAS_ZEROPOINTS2) {
        pipe->InitBuffer(inQueueZeroPoints2, 1, ubFactorQuant * sizeof(T_ZEROPOINTS));
    }
    if constexpr (HAS_Y2) {
        pipe->InitBuffer(outQueueY2, 1, baseNB8Align * sizeof(T_Y));
    }
    if constexpr (HAS_RESOUT) {
        pipe->InitBuffer(outQueueResOut, 1, baseNReduceAlign * sizeof(T_X));
    }
    pipe->InitBuffer(rstdBuf, ubFactorRstd * sizeof(float));
    pipe->InitBuffer(reduceBuf, reduceBufAlign * sizeof(float));
}

/**
 * @brief y = round2Int8(x * rstd * gamma * scales + zeropoints)
 *        Use muti cast(float32->int32->float32->half->int8) to round
 *        Use float32 VL_LENGTH
 */
template <typename T_X, typename T_Y, typename T_SCALES = float, typename T_ZEROPOINTS = float, bool HAS_SCALES = true,
          bool HAS_ZEROPOINTS = false, bool HAS_BETA = false, bool DIV_MODE = true, bool HAS_RESOUT = false,
          bool COMPUTE_FP32_SUM_ON_THE_FLY = false>
__aicore__ inline void ComputeY(LocalTensor<T_Y>& yLocal, LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal,
                                LocalTensor<T_X>& gammaLocal, LocalTensor<T_X>& betaLocal,
                                LocalTensor<T_SCALES>& scalesLocal, LocalTensor<T_ZEROPOINTS>& zeroPointsLocal,
                                uint32_t rstdOffset, uint32_t count, __ubuf__ T_X* resOutAddr = nullptr,
                                __ubuf__ float* xOutFp32Addr = nullptr, __ubuf__ T_X* x2Addr = nullptr)
{
    uint32_t sreg = (uint32_t)count;
    uint16_t repeatTimes = CeilDivision(count, V_LENGTH);

    __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ T_X* gammaAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
    __ubuf__ T_X* betaAddr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T_X*)betaLocal.GetPhyAddr();
    }
    __ubuf__ T_SCALES* scalesAddr = (__ubuf__ T_SCALES*)scalesLocal.GetPhyAddr();
    __ubuf__ T_ZEROPOINTS* zeroPointsAddr = (__ubuf__ T_ZEROPOINTS*)zeroPointsLocal.GetPhyAddr();
    __ubuf__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();

    asc_vf_call<AddRmsNormQuantComputeYVF<T_X, T_Y, T_SCALES, T_ZEROPOINTS, HAS_SCALES, HAS_ZEROPOINTS, HAS_BETA,
                                          DIV_MODE, HAS_RESOUT, COMPUTE_FP32_SUM_ON_THE_FLY>>(
        xAddr, rstdAddr, gammaAddr, betaAddr, scalesAddr, zeroPointsAddr, yAddr, resOutAddr, xOutFp32Addr, x2Addr,
        rstdOffset, sreg, repeatTimes);
}

} // namespace AddRmsNormQuant
#endif // _ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_
