/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_QUANT_STABLE_REDUCE_H_
#define ADD_RMS_NORM_QUANT_STABLE_REDUCE_H_

#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNormQuant {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr DivSpecificMode STABLE_DIV_MODE = {MaskMergeMode::ZEROING, true, DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// Halving before the sum also covers finite x1+x2 that overflows FP32.
template <typename T>
__simd_callee__ inline void LoadHalfSum(RegTensor<float>& sum, __ubuf__ T* x1, __ubuf__ T* x2, uint32_t offset,
                                        MaskReg& mask)
{
    RegTensor<float> a, b;
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(a, x1 + offset);
        LoadAlign(b, x2 + offset);
    } else {
        RegTensor<T> a16, b16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(a16, x1 + offset);
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(b16, x2 + offset);
        Cast<float, T, NormCommon::castTraitB162B32>(a, a16, mask);
        Cast<float, T, NormCommon::castTraitB162B32>(b, b16, mask);
    }
    Muls(a, a, 0.5f, mask);
    Muls(b, b, 0.5f, mask);
    Add(sum, a, b, mask);
}

__aicore__ inline void StableRmsWaitVector()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

// For N <= INT64_MAX, |normalized| <= sqrt(N). Weights <= 2^95
// therefore cannot overflow the FP32 affine numerator. Check once per core.
template <typename T, bool HAS_BETA>
__aicore__ inline bool NeedsAffineRecovery(LocalTensor<T> gamma, LocalTensor<T> beta, LocalTensor<float> scratch,
                                           uint32_t count)
{
    auto* gammaAddr = (__ubuf__ T*)gamma.GetPhyAddr();
    __ubuf__ T* betaAddr = nullptr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T*)beta.GetPhyAddr();
    }
    auto* dst = (__ubuf__ float*)scratch.GetPhyAddr();
    uint16_t loops = (count + NormCommon::V_LENGTH - 1) / NormCommon::V_LENGTH;
    __VEC_SCOPE__
    {
        RegTensor<float> acc, value, flag, one, zero, result;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        Duplicate(acc, 0.0f, full);
        Duplicate(one, 1.0f, full);
        Duplicate(zero, 0.0f, full);
        uint32_t remaining = count;
        for (uint16_t i = 0; i < loops; ++i) {
            MaskReg mask = UpdateMask<float>(remaining);
            MaskReg large, betaLarge;
            if constexpr (IsSameType<T, float>::value) {
                LoadAlign(value, gammaAddr + i * NormCommon::V_LENGTH);
            } else {
                RegTensor<T> narrow;
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(narrow, gammaAddr + i * NormCommon::V_LENGTH);
                Cast<float, T, NormCommon::castTraitB162B32>(value, narrow, mask);
            }
            Abs(value, value, mask);
            Compares<float, CMPMODE::GT>(large, value, 0x1p95f, mask);
            if constexpr (HAS_BETA) {
                if constexpr (IsSameType<T, float>::value) {
                    LoadAlign(value, betaAddr + i * NormCommon::V_LENGTH);
                } else {
                    RegTensor<T> narrow;
                    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(narrow, betaAddr + i * NormCommon::V_LENGTH);
                    Cast<float, T, NormCommon::castTraitB162B32>(value, narrow, mask);
                }
                Abs(value, value, mask);
                Compares<float, CMPMODE::GT>(betaLarge, value, 0x1p95f, mask);
                Or(large, large, betaLarge, mask);
            }
            // Reduce flags rather than weights: NaN must not hide another large lane.
            Select(flag, one, zero, large);
            Max<float, MaskMergeMode::MERGING>(acc, acc, flag, mask);
        }
        Reduce<ReduceType::MAX>(result, acc, full);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, result, full);
    }
    StableRmsWaitVector();
    return scratch.GetValue(0) != 0.0f;
}

// Scratch needs only one float and is reused after the original reduction.
template <typename T, bool IS_MAX>
__aicore__ inline float StableRmsPart(LocalTensor<T> x1, LocalTensor<T> x2, LocalTensor<float> scratch, uint32_t count,
                                      float rowMax = 1.0f)
{
    auto* a = (__ubuf__ T*)x1.GetPhyAddr();
    auto* b = (__ubuf__ T*)x2.GetPhyAddr();
    auto* dst = (__ubuf__ float*)scratch.GetPhyAddr();
    uint16_t loops = (count + NormCommon::V_LENGTH - 1) / NormCommon::V_LENGTH;
    __VEC_SCOPE__
    {
        RegTensor<float> acc, value, result, scale;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        Duplicate(acc, 0.0f, full);
        Duplicate(scale, rowMax, full);
        uint32_t remaining = count;
        for (uint16_t i = 0; i < loops; ++i) {
            MaskReg mask = UpdateMask<float>(remaining);
            LoadHalfSum(value, a, b, i * NormCommon::V_LENGTH, mask);
            if constexpr (IS_MAX) {
                Abs(value, value, mask);
                Max<float, MaskMergeMode::MERGING>(acc, acc, value, mask);
            } else {
                Div<float, &STABLE_DIV_MODE>(value, value, scale, mask);
                Mul(value, value, value, mask);
                Add<float, MaskMergeMode::MERGING>(acc, acc, value, mask);
            }
        }
        if constexpr (IS_MAX) {
            Reduce<ReduceType::MAX>(result, acc, full);
        } else {
            Reduce<ReduceType::SUM>(result, acc, full);
        }
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, result, full);
    }
    StableRmsWaitVector();
    return scratch.GetValue(0);
}

__aicore__ inline void StoreStableRstd(LocalTensor<float> rstd, uint32_t offset, float squareSum, float avgFactor,
                                       float epsilon, float rowMax)
{
    auto* dst = (__ubuf__ float*)rstd.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> var, eps, scale, root, one, inv;
        MaskReg mask = CreateMask<float, MaskPattern::ALL>();
        Duplicate(var, squareSum, mask);
        Muls(var, var, avgFactor, mask);
        Duplicate(eps, epsilon, mask);
        Duplicate(scale, rowMax, mask);
        // epsilon / (2*rowMax)^2 without forming the overflowing square.
        Div<float, &STABLE_DIV_MODE>(eps, eps, scale, mask);
        Div<float, &STABLE_DIV_MODE>(eps, eps, scale, mask);
        Muls(eps, eps, 0.25f, mask);
        Add(var, var, eps, mask);
        Sqrt(root, var, mask);
        Duplicate(one, 1.0f, mask);
        Div<float, &STABLE_DIV_MODE>(inv, one, root, mask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + offset, inv, mask);
    }
}

template <typename T>
__aicore__ inline void StoreScaledSum(LocalTensor<T> x1, LocalTensor<T> x2, LocalTensor<float> dstLocal, uint32_t count,
                                      float rowMax)
{
    auto* a = (__ubuf__ T*)x1.GetPhyAddr();
    auto* b = (__ubuf__ T*)x2.GetPhyAddr();
    auto* dst = (__ubuf__ float*)dstLocal.GetPhyAddr();
    uint16_t loops = (count + NormCommon::V_LENGTH - 1) / NormCommon::V_LENGTH;
    __VEC_SCOPE__
    {
        RegTensor<float> value, scale;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        Duplicate(scale, rowMax, full);
        uint32_t remaining = count;
        for (uint16_t i = 0; i < loops; ++i) {
            MaskReg mask = UpdateMask<float>(remaining);
            LoadHalfSum(value, a, b, i * NormCommon::V_LENGTH, mask);
            Div<float, &STABLE_DIV_MODE>(value, value, scale, mask);
            StoreAlign(dst + i * NormCommon::V_LENGTH, value, mask);
        }
    }
}
} // namespace AddRmsNormQuant
#endif // ADD_RMS_NORM_QUANT_STABLE_REDUCE_H_
