/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_regbase_common.h
 * \brief Common utilities for AddRmsNormQuantV2 arch35 kernels with res_out support.
 */
#ifndef ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
#define ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_

#include "kernel_operator.h"
#include "../../../add_rms_norm_quant/op_kernel/arch35/add_rms_norm_quant_regbase_common.h"

namespace AddRmsNormQuantV2 {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using namespace AddRmsNormQuant;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;
using RmsNorm::CopyInX;
using RmsNorm::CopyOutX;
using RmsNorm::CopyOutY;

constexpr AscendC::MicroAPI::CastTrait castTraitFp322Bf16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::MicroAPI::RoundMode::CAST_RINT,
};

/**
 * @brief Set global buffers for V2, with optional res_out support.
 *        Extends V1's SetQuantGlobalBuffers by adding resOutGm.
 */
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
__aicore__ inline void SetQuantGlobalBuffersV2(
    GlobalTensor<T_X>& x1Gm, GlobalTensor<T_X>& x2Gm, GlobalTensor<T_X>& gammaGm, GlobalTensor<T_X>& betaGm,
    GlobalTensor<T_SCALES>& scales1Gm, GlobalTensor<T_SCALES>& scales2Gm,
    GlobalTensor<T_ZEROPOINTS>& zeroPoints1Gm, GlobalTensor<T_ZEROPOINTS>& zeroPoints2Gm,
    GlobalTensor<T_Y>& y1Gm, GlobalTensor<T_Y>& y2Gm, GlobalTensor<T_X>& xGm,
    GlobalTensor<T_X>& resOutGm,
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2,
    GM_ADDR zeroPoints1, GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x,
    GM_ADDR resOut,
    uint64_t blockIdx, uint64_t mPerCore, uint64_t mCore, uint64_t numN)
{
    constexpr bool HAS_RES_OUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t BASE_KEY = (TILING_KEY % 1000);
    constexpr bool HAS_BETA = ((BASE_KEY / 100) == 1);
    constexpr uint64_t INPUT_KEY = ((BASE_KEY % 100) / 10);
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
    if constexpr (HAS_SCALE2) {
        scales2Gm.SetGlobalBuffer((__gm__ T_SCALES*)scales2, numN);
    }
    if constexpr (HAS_ZEROPOINTS1) {
        zeroPoints1Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints1, numN);
    }
    if constexpr (HAS_ZEROPOINTS2) {
        zeroPoints2Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints2, numN);
    }
    if constexpr (HAS_RES_OUT) {
        resOutGm.SetGlobalBuffer((__gm__ T_X*)resOut + gmOffset, gmLen);
    }
}

/**
 * @brief Init pipe buffers for V2, with optional res_out queue.
 *        Extends V1's InitQuantPipeBuffers by adding outQueueResOut.
 */
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
__aicore__ inline void InitQuantPipeBuffersV2(
    TPipe* pipe, TQue<QuePosition::VECIN, 1>& inQueueX1, TQue<QuePosition::VECIN, 1>& inQueueX2,
    TQue<QuePosition::VECOUT, 1>& outQueueX, TQue<QuePosition::VECIN, 1>& inQueueGamma,
    TQue<QuePosition::VECIN, 1>& inQueueBeta, TQue<QuePosition::VECIN, 1>& inQueueScales1,
    TQue<QuePosition::VECIN, 1>& inQueueScales2, TQue<QuePosition::VECIN, 1>& inQueueZeroPoints1,
    TQue<QuePosition::VECIN, 1>& inQueueZeroPoints2, TQue<QuePosition::VECOUT, 1>& outQueueY1,
    TQue<QuePosition::VECOUT, 1>& outQueueY2, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    TBuf<TPosition::VECCALC>& rstdBuf,
    TBuf<TPosition::VECCALC>& reduceBuf, uint64_t baseNReduceAlign, uint64_t baseNDtypeAlign,
    uint64_t baseNB8Align, uint64_t baseN, uint64_t reduceBufAlign)
{
    constexpr bool HAS_RES_OUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t BASE_KEY = (TILING_KEY % 1000);
    constexpr bool HAS_BETA = ((BASE_KEY / 100) == 1);
    constexpr uint64_t INPUT_KEY = ((BASE_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);
    constexpr bool HAS_Y2 = (HAS_SCALE2 || HAS_ZEROPOINTS2);

    uint64_t ubFactorQuant = CeilAlign(baseN, BLOCK_SIZE / sizeof(T_SCALES));
    uint64_t ubFactorRstd = B32_BLOCK_NUM;
    pipe->InitBuffer(inQueueX1, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(inQueueX2, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(outQueueX, 1, baseNReduceAlign * sizeof(T_X));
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
    if constexpr (HAS_RES_OUT) {
        pipe->InitBuffer(outQueueResOut, 1, baseNB8Align * sizeof(T_X));
    }
    pipe->InitBuffer(rstdBuf, ubFactorRstd * sizeof(float));
    pipe->InitBuffer(reduceBuf, reduceBufAlign * sizeof(float));
}

/**
 * @brief Compute res_out = x * rstd * gamma (NO beta).
 *        res_out is the rmsnorm output before beta addition.
 * @param resOutLocal Output tensor for res_out (T_X type)
 * @param xLocal Input x = x1 + x2 (T_X type, from ReduceSumRstd)
 * @param rstdLocal Reciprocal of RMS (float type, per-row value)
 * @param gammaLocal Gamma weights (T_X type)
 * @param rstdOffset Row index for rstd lookup
 * @param count Number of elements (baseNDtypeAlign)
 */
template <typename T_X>
__aicore__ inline void ComputeResOut(
    LocalTensor<T_X>& resOutLocal, LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal,
    LocalTensor<T_X>& gammaLocal, uint32_t rstdOffset, uint32_t count)
{
    uint32_t sreg = (uint32_t)count;
    uint16_t repeatTimes = CeilDivision(count, V_LENGTH);

    __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T_X* gammaAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
    __local_mem__ T_X* resAddr = (__ubuf__ T_X*)resOutLocal.GetPhyAddr();

    if constexpr (IsSameType<T_X, float>::value) {
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, rstdReg, gammaReg;
            MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy(xReg, xAddr + i * V_LENGTH);
                DataCopy(gammaReg, gammaAddr + i * V_LENGTH);
                Mul(xReg, xReg, rstdReg, maskReg);
                Mul(xReg, xReg, gammaReg, maskReg);
                DataCopy<float, StoreDist::DIST_PACK4_B32>(resAddr + i * V_LENGTH, xReg, maskReg);
            }
        }
    } else {
        // half or bfloat16: cast to fp32, compute, cast back
        __VEC_SCOPE__
        {
            RegTensor<T_X> xReg, gammaReg;
            RegTensor<float> rstdReg, xRegFp32, gammaRegFp32;
            RegTensor<T_X> resReg;
            MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * V_LENGTH);
                Cast<float, T_X, NormCommon::castTraitB162B32>(xRegFp32, xReg, maskReg);
                Cast<float, T_X, NormCommon::castTraitB162B32>(gammaRegFp32, gammaReg, maskReg);
                Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (IsSameType<T_X, half>::value) {
                    Cast<T_X, float, castTraitFp322Fp16>(resReg, xRegFp32, maskReg);
                } else {
                    Cast<T_X, float, castTraitFp322Bf16>(resReg, xRegFp32, maskReg);
                }
                DataCopy<T_X, StoreDist::DIST_PACK_B32>(resAddr + i * V_LENGTH, resReg, maskReg);
            }
        }
    }
}

/**
 * @brief Copy out res_out from queue to GM.
 */
template <typename T_X>
__aicore__ inline void CopyOutResOut(
    GlobalTensor<T_X>& resOutGm, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    uint64_t gmOffset, uint64_t numN)
{
    LocalTensor<T_X> resLocal = outQueueResOut.DeQue<T_X>();
    RmsNorm::YCopyOutImpl<T_X>(resOutGm, resLocal, gmOffset, numN);
    outQueueResOut.FreeTensor(resLocal);
}

} // namespace AddRmsNormQuantV2
#endif // ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
