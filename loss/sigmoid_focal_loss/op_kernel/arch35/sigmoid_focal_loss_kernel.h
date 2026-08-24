/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "adv_api/math/power.h"
#include "adv_api/reduce/reduce.h"
#include "sigmoid_focal_loss_struct.h"
#include "sigmoid_focal_loss_tiling_data.h"

namespace SigmoidFocalLoss {

using namespace AscendC;

constexpr uint32_t kVlF32 = 64;
constexpr float kFp32Min = 1.17549435e-38f;

constexpr Reg::CastTrait kCastToFp32{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_NONE};
constexpr Reg::CastTrait kCastI32ToFp32{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::CAST_NONE};
constexpr Reg::CastTrait kCastFromFp32{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                       RoundMode::CAST_RINT};
constexpr Reg::DivSpecificMode kDivPrecisionMode{Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_0ULP_FTZ_FALSE};
constexpr PowerConfig kPowerPrecisionConfig{PowerAlgo::DOUBLE_FLOAT_TECH};

__simd_callee__ inline void RefineMidrangeExp(Reg::RegTensor<float>& expReg, Reg::RegTensor<float>& absXReg,
                                              Reg::MaskReg& mask)
{
    Reg::RegTensor<float> lowerReg, upperReg, rReg, polyReg;
    Reg::MaskReg lowerMask, upperMask, refineMask;
    Reg::Duplicate(lowerReg, 4.5f, mask);
    Reg::Duplicate(upperReg, 6.0f, mask);
    Reg::Compare<float, CMPMODE::GE>(lowerMask, absXReg, lowerReg, mask);
    Reg::Compare<float, CMPMODE::LE>(upperMask, absXReg, upperReg, mask);
    Reg::And(refineMask, lowerMask, upperMask, mask);

    // Degree-10 Taylor expansion of exp(-x), centered at x=5.125.
    Reg::Duplicate(rReg, 5.125f, refineMask);
    Reg::Sub(rReg, rReg, absXReg, refineMask);
    Reg::Duplicate(polyReg, 1.63861809868e-9f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.63861809868e-8f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.47475628881e-7f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.17980503105e-6f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 8.25863521732e-6f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 4.95518113039e-5f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 2.47759056520e-4f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 9.91036226079e-4f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 2.97310867824e-3f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 5.94621735647e-3f, refineMask);
    Reg::Mul(polyReg, polyReg, rReg, refineMask);
    Reg::Adds(polyReg, polyReg, 5.94621735647e-3f, refineMask);
    Reg::Select<float>(expReg, polyReg, expReg, refineMask);
}

__simd_callee__ inline void RefineLogNearOne(Reg::RegTensor<float>& logReg, Reg::RegTensor<float>& complementReg,
                                             Reg::MaskReg& mask)
{
    Reg::RegTensor<float> thresholdReg, polyReg;
    Reg::MaskReg refineMask;
    Reg::Duplicate(thresholdReg, 0.011f, mask);
    Reg::Compare<float, CMPMODE::LE>(refineMask, complementReg, thresholdReg, mask);

    // log(1-q) = -q * (1 + q/2 + ...); Horner order avoids cancellation near one.
    Reg::Duplicate(polyReg, 1.0f / 6.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.0f / 5.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.0f / 4.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.0f / 3.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.0f / 2.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Adds(polyReg, polyReg, 1.0f, refineMask);
    Reg::Mul(polyReg, polyReg, complementReg, refineMask);
    Reg::Muls(polyReg, polyReg, -1.0f, refineMask);
    Reg::Select<float>(logReg, polyReg, logReg, refineMask);
}

template <typename DType>
__simd_vf__ inline void CastInputsVf(__ubuf__ DType* pred, __ubuf__ int32_t* target, __ubuf__ float* predF32,
                                     __ubuf__ float* targetF32, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> xReg, targetF32Reg;
        Reg::RegTensor<int32_t> targetReg;
        if constexpr (IsSameType<DType, float>::value) {
            Reg::LoadAlign(xReg, reinterpret_cast<__ubuf__ float*>(pred) + off);
        } else {
            Reg::RegTensor<DType> predReg;
            Reg::LoadAlign<DType, Reg::LoadDist::DIST_UNPACK_B16>(predReg, pred + off);
            Reg::Cast<float, DType, kCastToFp32>(xReg, predReg, mask);
        }
        Reg::LoadAlign(targetReg, target + off);
        Reg::Cast<float, int32_t, kCastI32ToFp32>(targetF32Reg, targetReg, mask);
        Reg::StoreAlign(predF32 + off, xReg, mask);
        Reg::StoreAlign(targetF32 + off, targetF32Reg, mask);
    }
}

__simd_vf__ inline void StableSigmoidVf(__ubuf__ float* pred, __ubuf__ float* probability, uint32_t count,
                                        uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::MaskReg nonNegative;
        Reg::RegTensor<float> xReg, expReg, denominatorReg, positiveReg, negativeReg, zeroReg;
        Reg::LoadAlign(xReg, pred + off);
        Reg::Abs(negativeReg, xReg, mask);
        Reg::Muls(expReg, negativeReg, -1.0f, mask);
        Reg::Exp(expReg, expReg, mask);
        RefineMidrangeExp(expReg, negativeReg, mask);
        Reg::Adds(denominatorReg, expReg, 1.0f, mask);
        Reg::Duplicate(positiveReg, 1.0f, mask);
        Reg::Div<float, &kDivPrecisionMode>(positiveReg, positiveReg, denominatorReg, mask);
        Reg::Mul(negativeReg, expReg, positiveReg, mask);
        Reg::Duplicate(zeroReg, 0.0f, mask);
        Reg::Compare<float, CMPMODE::GE>(nonNegative, xReg, zeroReg, mask);
        Reg::Select<float>(positiveReg, positiveReg, negativeReg, nonNegative);
        Reg::StoreAlign(probability + off, positiveReg, mask);
    }
}

__simd_vf__ inline void BcePtVf(__ubuf__ float* target, __ubuf__ float* probability, __ubuf__ float* bce,
                                __ubuf__ float* pt, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> tReg, pReg, qReg, oneMinusTReg, minReg;
        Reg::RegTensor<float> logPReg, logQReg, firstReg, secondReg;
        Reg::LoadAlign(tReg, target + off);
        Reg::LoadAlign(pReg, probability + off);
        Reg::Duplicate(qReg, 1.0f, mask);
        Reg::Sub(qReg, qReg, pReg, mask);
        Reg::Duplicate(oneMinusTReg, 1.0f, mask);
        Reg::Sub(oneMinusTReg, oneMinusTReg, tReg, mask);
        Reg::Duplicate(minReg, kFp32Min, mask);
        Reg::Max(logPReg, pReg, minReg, mask);
        Reg::Max(logQReg, qReg, minReg, mask);
        Reg::Log(logPReg, logPReg, mask);
        Reg::Log(logQReg, logQReg, mask);
        RefineLogNearOne(logPReg, qReg, mask);
        RefineLogNearOne(logQReg, pReg, mask);
        Reg::Mul(firstReg, tReg, logPReg, mask);
        Reg::Mul(secondReg, oneMinusTReg, logQReg, mask);
        Reg::Add(firstReg, firstReg, secondReg, mask);
        Reg::Muls(firstReg, firstReg, -1.0f, mask);
        Reg::StoreAlign(bce + off, firstReg, mask);
        Reg::Mul(firstReg, qReg, tReg, mask);
        Reg::Mul(secondReg, pReg, oneMinusTReg, mask);
        Reg::Add(firstReg, firstReg, secondReg, mask);
        Reg::StoreAlign(pt + off, firstReg, mask);
    }
}

template <int GammaInteger>
__simd_vf__ inline void FocalLossVf(__ubuf__ float* target, __ubuf__ float* bce, __ubuf__ float* pt,
                                    __ubuf__ float* loss, float alpha, float gamma, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> tReg, bceReg, ptReg, minReg;
        Reg::RegTensor<float> oneMinusTReg, alphaReg, otherAlphaReg;
        Reg::LoadAlign(tReg, target + off);
        Reg::LoadAlign(bceReg, bce + off);
        Reg::LoadAlign(ptReg, pt + off);
        Reg::Duplicate(minReg, kFp32Min, mask);
        Reg::Max(ptReg, ptReg, minReg, mask);
        if constexpr (GammaInteger == -1) {
            // pt already contains the high-precision Power result.
        } else if constexpr (GammaInteger == 2) {
            Reg::Mul(ptReg, ptReg, ptReg, mask);
        } else if constexpr (GammaInteger == 5) {
            Reg::Mul(otherAlphaReg, ptReg, ptReg, mask);
            Reg::Mul(minReg, otherAlphaReg, otherAlphaReg, mask);
            Reg::Mul(ptReg, minReg, ptReg, mask);
        } else {
            Reg::Log(ptReg, ptReg, mask);
            Reg::Muls(ptReg, ptReg, gamma, mask);
            Reg::Exp(ptReg, ptReg, mask);
        }
        Reg::Duplicate(oneMinusTReg, 1.0f, mask);
        Reg::Sub(oneMinusTReg, oneMinusTReg, tReg, mask);
        Reg::Muls(alphaReg, tReg, alpha, mask);
        Reg::Muls(otherAlphaReg, oneMinusTReg, 1.0f - alpha, mask);
        Reg::Add(alphaReg, alphaReg, otherAlphaReg, mask);
        Reg::Mul(bceReg, bceReg, alphaReg, mask);
        Reg::Mul(bceReg, bceReg, ptReg, mask);
        Reg::StoreAlign(loss + off, bceReg, mask);
    }
}

template <typename DType>
__simd_vf__ inline void ApplyWeightVf(__ubuf__ DType* weight, __ubuf__ float* loss, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> weightF32Reg, lossReg;
        if constexpr (IsSameType<DType, float>::value) {
            Reg::LoadAlign(weightF32Reg, reinterpret_cast<__ubuf__ float*>(weight) + off);
        } else {
            Reg::RegTensor<DType> weightReg;
            Reg::LoadAlign<DType, Reg::LoadDist::DIST_UNPACK_B16>(weightReg, weight + off);
            Reg::Cast<float, DType, kCastToFp32>(weightF32Reg, weightReg, mask);
        }
        Reg::LoadAlign(lossReg, loss + off);
        Reg::Mul(lossReg, lossReg, weightF32Reg, mask);
        Reg::StoreAlign(loss + off, lossReg, mask);
    }
}

template <typename DType>
__simd_vf__ inline void CastOutputVf(__ubuf__ float* loss, __ubuf__ DType* output, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> lossReg;
        Reg::LoadAlign(lossReg, loss + off);
        if constexpr (IsSameType<DType, float>::value) {
            Reg::StoreAlign(reinterpret_cast<__ubuf__ float*>(output) + off, lossReg, mask);
        } else {
            Reg::RegTensor<DType> outputReg;
            Reg::Cast<DType, float, kCastFromFp32>(outputReg, lossReg, mask);
            Reg::StoreAlign<DType, Reg::StoreDist::DIST_PACK_B32>(output + off, outputReg, mask);
        }
    }
}

template <typename DType, int GammaInteger>
__simd_vf__ inline void FocalPreElewiseVf(__ubuf__ DType* pred, __ubuf__ int32_t* target, __ubuf__ float* loss,
                                          float alpha, float gamma, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> xReg, tReg, value0, value1, value2, value3;
        if constexpr (IsSameType<DType, float>::value) {
            Reg::LoadAlign(xReg, reinterpret_cast<__ubuf__ float*>(pred) + off);
        } else {
            Reg::RegTensor<DType> predReg;
            Reg::LoadAlign<DType, Reg::LoadDist::DIST_UNPACK_B16>(predReg, pred + off);
            Reg::Cast<float, DType, kCastToFp32>(xReg, predReg, mask);
        }
        Reg::RegTensor<int32_t> targetReg;
        Reg::LoadAlign(targetReg, target + off);
        Reg::Cast<float, int32_t, kCastI32ToFp32>(tReg, targetReg, mask);

        Reg::Abs(value3, xReg, mask);
        Reg::Muls(value0, value3, -1.0f, mask);
        Reg::Exp(value0, value0, mask);
        RefineMidrangeExp(value0, value3, mask);
        Reg::Adds(value1, value0, 1.0f, mask);
        Reg::Duplicate(value2, 1.0f, mask);
        Reg::Div<float, &kDivPrecisionMode>(value2, value2, value1, mask);
        Reg::Mul(value3, value0, value2, mask);
        Reg::Duplicate(value1, 0.0f, mask);
        Reg::MaskReg nonNegative;
        Reg::Compare<float, CMPMODE::GE>(nonNegative, xReg, value1, mask);
        Reg::Select<float>(value2, value2, value3, nonNegative);

        Reg::Duplicate(value0, 1.0f, mask);
        Reg::Sub(value0, value0, value2, mask);
        Reg::Duplicate(value1, 1.0f, mask);
        Reg::Sub(value1, value1, tReg, mask);
        Reg::Duplicate(value3, kFp32Min, mask);
        Reg::Max(xReg, value2, value3, mask);
        Reg::Log(xReg, xReg, mask);
        Reg::Max(value3, value0, value3, mask);
        Reg::Log(value3, value3, mask);
        RefineLogNearOne(xReg, value0, mask);
        RefineLogNearOne(value3, value2, mask);
        Reg::Mul(xReg, tReg, xReg, mask);
        Reg::Mul(value3, value1, value3, mask);
        Reg::Add(xReg, xReg, value3, mask);
        Reg::Muls(xReg, xReg, -1.0f, mask);

        Reg::Mul(value3, value0, tReg, mask);
        Reg::Mul(value0, value2, value1, mask);
        Reg::Add(value3, value3, value0, mask);
        Reg::Duplicate(value0, kFp32Min, mask);
        Reg::Max(value3, value3, value0, mask);
        if constexpr (GammaInteger == 2) {
            Reg::Mul(value3, value3, value3, mask);
        } else if constexpr (GammaInteger == 5) {
            Reg::Mul(value0, value3, value3, mask);
            Reg::Mul(value2, value0, value0, mask);
            Reg::Mul(value3, value2, value3, mask);
        } else {
            Reg::Log(value3, value3, mask);
            Reg::Muls(value3, value3, gamma, mask);
            Reg::Exp(value3, value3, mask);
        }
        Reg::Muls(value2, tReg, alpha, mask);
        Reg::Muls(value1, value1, 1.0f - alpha, mask);
        Reg::Add(value2, value2, value1, mask);
        Reg::Mul(xReg, xReg, value2, mask);
        Reg::Mul(xReg, xReg, value3, mask);
        Reg::StoreAlign(loss + off, xReg, mask);
    }
}

__simd_vf__ inline void ClearHeadPadVf(__ubuf__ float* loss, uint32_t alignedStart, uint32_t preserve, uint32_t span)
{
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f);
    uint32_t end = span;
    uint32_t keep = preserve;
    auto endMask = Reg::UpdateMask<float>(end);
    auto keepMask = Reg::UpdateMask<float>(keep);
    auto allMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg notKeep, writeMask;
    Reg::Not(notKeep, keepMask, allMask);
    Reg::And(writeMask, endMask, notKeep, allMask);
    Reg::StoreAlign(loss + alignedStart, zero, writeMask);
}

__simd_vf__ inline void ClearExtensionVf(__ubuf__ float* loss, uint32_t count, uint16_t repeat)
{
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f);
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::StoreAlign(loss + off, zero, mask);
    }
}

__simd_vf__ inline void MergeReductionSlotsVf(__ubuf__ float* lhs, __ubuf__ float* rhs, uint32_t count, uint16_t repeat)
{
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> lhsReg, rhsReg;
        Reg::LoadAlign(lhsReg, lhs + off);
        Reg::LoadAlign(rhsReg, rhs + off);
        Reg::Add(lhsReg, lhsReg, rhsReg, mask);
        Reg::StoreAlign(lhs + off, lhsReg, mask);
    }
}

__simd_vf__ inline void ClearCacheTreeVf(__ubuf__ float* cache, uint32_t count, uint16_t repeat)
{
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f);
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeat; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVlF32);
        auto mask = Reg::UpdateMask<float>(remain);
        Reg::StoreAlign(cache + off, zero, mask);
    }
}

__simd_vf__ inline void DoCachingVf(__ubuf__ float* src, __ubuf__ float* cache, uint32_t levelStride,
                                    int32_t levelOffset, uint16_t cacheLevel)
{
    Reg::RegTensor<float> accumulator, cached;
    uint32_t remain = 1;
    auto mask = Reg::UpdateMask<float>(remain);
    Reg::LoadAlign(accumulator, src);
    for (uint16_t level = 0; level < cacheLevel; ++level) {
        Reg::LoadAlign(cached, cache + static_cast<int32_t>(level) * static_cast<int32_t>(levelStride));
        Reg::Add(accumulator, accumulator, cached, mask);
    }
    Reg::StoreAlign(cache + levelOffset, accumulator, mask);
}

template <typename DType>
__simd_vf__ inline void PostElewiseVf(__ubuf__ float* src, __ubuf__ DType* output, float scale)
{
    uint32_t remain = 1;
    auto mask = Reg::UpdateMask<float>(remain);
    Reg::RegTensor<float> value;
    Reg::LoadAlign(value, src);
    Reg::Muls(value, value, scale, mask);
    if constexpr (IsSameType<DType, float>::value) {
        Reg::StoreAlign(reinterpret_cast<__ubuf__ float*>(output), value, mask);
    } else {
        Reg::RegTensor<DType> narrowed;
        Reg::Cast<DType, float, kCastFromFp32>(narrowed, value, mask);
        Reg::StoreAlign<DType, Reg::StoreDist::DIST_PACK_B32>(output, narrowed, mask);
    }
}

template <typename DType, uint32_t templateType>
class Kernel {
public:
    using D_T = DType;

    __aicore__ inline void Init(GM_ADDR pred, GM_ADDR target, GM_ADDR weight, GM_ADDR y,
                                const SigmoidFocalLossTilingData* tilingData)
    {
        td_ = tilingData;
        predGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(pred));
        targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(target));
        if (td_->hasWeight != 0) {
            weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(weight));
        }
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(y));
        if constexpr (templateType == SIGMOID_FOCAL_LOSS_ELEWISE) {
            elewiseTile_ = td_->elewiseTile;
            const uint32_t tile = static_cast<uint32_t>(elewiseTile_);
            pipe_.InitBuffer(predQue_, 1, tile * sizeof(D_T));
            pipe_.InitBuffer(targetQue_, 1, tile * sizeof(int32_t));
            pipe_.InitBuffer(weightQue_, 1, tile * sizeof(D_T));
            pipe_.InitBuffer(tmpBuf_, 4U * tile * sizeof(float));
            pipe_.InitBuffer(powerTmpBuf_, td_->powerTmpBufferSize);
            pipe_.InitBuffer(outQue_, 1, tile * sizeof(D_T));
        } else {
            pipe_.InitBuffer(predQue_, 2, td_->preReduceUbSize);
            pipe_.InitBuffer(targetQue_, 1, td_->preReduceUbSize);
            pipe_.InitBuffer(tmpBuf_, 2 * td_->tmpBufUbSize);
            pipe_.InitBuffer(cacheBuf_, td_->cacheBufUbSize);
            pipe_.InitBuffer(outQue_, 1, td_->postReduceUbSize);
        }
    }

    __aicore__ inline void InitGroup(GM_ADDR pred, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace,
                                     const SigmoidFocalLossTilingData* tilingData)
    {
        Init(pred, target, weight, y, tilingData);
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    }

    __aicore__ inline void Process()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= td_->usedCoreNum) {
            return;
        }
        if constexpr (templateType == SIGMOID_FOCAL_LOSS_ELEWISE) {
            const bool isTailBlock = blockIdx + 1 == td_->blockNum;
            const int64_t blockElements = isTailBlock ? td_->blockTail : td_->blockFormer;
            const int64_t loops = (blockElements + elewiseTile_ - 1) / elewiseTile_;
            const int64_t tail = blockElements - (loops - 1) * elewiseTile_;
            const int64_t blockOffset = blockIdx * td_->blockFormer;
            for (int64_t i = 0; i < loops; ++i) {
                const uint32_t count = static_cast<uint32_t>(i + 1 == loops ? tail : elewiseTile_);
                const int64_t offset = blockOffset + i * elewiseTile_;
                CopyIn(offset, count);
                Compute(count);
                CopyOut(offset, count);
            }
        } else {
            ProcessReduction();
            PostElewiseAndCopyOut();
        }
    }

    __aicore__ inline void ProcessGroup()
    {
        Phase1Process();
        SyncAll();
        Phase2Process();
    }

private:
    __aicore__ inline uint64_t FindNearestPower2(uint64_t value) const
    {
        if (value == 0) {
            return 0;
        }
        if (value <= 2) {
            return 1;
        }
        if (value <= 4) {
            return 2;
        }
        const uint64_t power = 63U - AscendC::ScalarCountLeadingZero(value - 1U);
        return static_cast<uint64_t>(1) << power;
    }

    __aicore__ inline uint64_t CalLog2(uint64_t value) const
    {
        uint64_t result = 0;
        while (value > 1) {
            value >>= 1;
            ++result;
        }
        return result;
    }

    __aicore__ inline uint16_t GetCacheId(int64_t index) const
    {
        const uint64_t value = static_cast<uint64_t>(index);
        return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(value ^ (value + 1U)) - 1U);
    }

    template <typename T>
    __aicore__ inline void CopyInTensor(LocalTensor<T>& local, GlobalTensor<T>& global, int64_t offset, uint32_t count)
    {
        DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = count * sizeof(T);
        params.srcStride = 0;
        params.dstStride = 0;
        const uint32_t alignElements = 32 / sizeof(T);
        const uint8_t rightPad = static_cast<uint8_t>((alignElements - count % alignElements) % alignElements);
        DataCopyPadExtParams<T> pad{true, 0, rightPad, static_cast<T>(0)};
        DataCopyPad(local, global[offset], params, pad);
    }

    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        LocalTensor<D_T> pred = predQue_.AllocTensor<D_T>();
        LocalTensor<int32_t> target = targetQue_.AllocTensor<int32_t>();
        CopyInTensor(pred, predGm_, offset, count);
        CopyInTensor(target, targetGm_, offset, count);
        predQue_.EnQue(pred);
        targetQue_.EnQue(target);
        if (td_->hasWeight != 0) {
            LocalTensor<D_T> weight = weightQue_.AllocTensor<D_T>();
            CopyInTensor(weight, weightGm_, offset, count);
            weightQue_.EnQue(weight);
        }
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<D_T> pred = predQue_.DeQue<D_T>();
        LocalTensor<int32_t> target = targetQue_.DeQue<int32_t>();
        LocalTensor<D_T> output = outQue_.AllocTensor<D_T>();
        LocalTensor<float> scratch = tmpBuf_.Get<float>();
        const uint32_t tile = static_cast<uint32_t>(elewiseTile_);
        __ubuf__ float* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
        __ubuf__ float* value0 = scratchPtr;
        __ubuf__ float* value1 = scratchPtr + tile;
        __ubuf__ float* value2 = scratchPtr + 2 * tile;
        __ubuf__ float* value3 = scratchPtr + 3 * tile;
        __ubuf__ D_T* predPtr = reinterpret_cast<__ubuf__ D_T*>(pred.GetPhyAddr());
        __ubuf__ int32_t* targetPtr = reinterpret_cast<__ubuf__ int32_t*>(target.GetPhyAddr());
        const uint16_t repeat = static_cast<uint16_t>((count + kVlF32 - 1) / kVlF32);

        asc_vf_call<CastInputsVf<D_T>>(predPtr, targetPtr, value0, value1, count, repeat);
        asc_vf_call<StableSigmoidVf>(value0, value2, count, repeat);
        asc_vf_call<BcePtVf>(value1, value2, value0, value3, count, repeat);
        if (td_->gamma == 2.0f) {
            asc_vf_call<FocalLossVf<2>>(value1, value0, value3, value2, td_->alpha, td_->gamma, count, repeat);
        } else if (td_->gamma == 5.0f) {
            asc_vf_call<FocalLossVf<5>>(value1, value0, value3, value2, td_->alpha, td_->gamma, count, repeat);
        } else {
            LocalTensor<float> power = scratch[static_cast<int32_t>(2U * tile)];
            LocalTensor<float> pt = scratch[static_cast<int32_t>(3U * tile)];
            LocalTensor<uint8_t> powerTmp = powerTmpBuf_.Get<uint8_t>();
            AscendC::Power<float, false, kPowerPrecisionConfig>(power, pt, td_->gamma, powerTmp, count);
            asc_vf_call<FocalLossVf<-1>>(value1, value0, value2, value3, td_->alpha, td_->gamma, count, repeat);
        }
        __ubuf__ float* lossPtr = td_->gamma == 2.0f || td_->gamma == 5.0f ? value2 : value3;
        if (td_->hasWeight != 0) {
            LocalTensor<D_T> weight = weightQue_.DeQue<D_T>();
            __ubuf__ D_T* weightPtr = reinterpret_cast<__ubuf__ D_T*>(weight.GetPhyAddr());
            asc_vf_call<ApplyWeightVf<D_T>>(weightPtr, lossPtr, count, repeat);
            weightQue_.FreeTensor(weight);
        }
        __ubuf__ D_T* outputPtr = reinterpret_cast<__ubuf__ D_T*>(output.GetPhyAddr());
        asc_vf_call<CastOutputVf<D_T>>(lossPtr, outputPtr, count, repeat);
        predQue_.FreeTensor(pred);
        targetQue_.FreeTensor(target);
        outQue_.EnQue(output);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        LocalTensor<D_T> output = outQue_.DeQue<D_T>();
        DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = count * sizeof(D_T);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(yGm_[offset], output, params);
        outQue_.FreeTensor(output);
    }

    __aicore__ inline void ProcessReductionChunk(int64_t chunkIndex, uint32_t slot)
    {
        const int64_t offset = chunkIndex * td_->rUbFactor;
        const int64_t remaining = td_->totalElements - offset;
        const uint32_t count = static_cast<uint32_t>(remaining < td_->rUbFactor ? remaining : td_->rUbFactor);
        LocalTensor<D_T> pred = predQue_.AllocTensor<D_T>();
        LocalTensor<int32_t> target = targetQue_.AllocTensor<int32_t>();
        CopyInTensor(pred, predGm_, offset, count);
        CopyInTensor(target, targetGm_, offset, count);
        predQue_.EnQue(pred);
        targetQue_.EnQue(target);
        LocalTensor<D_T> predInput = predQue_.DeQue<D_T>();
        LocalTensor<int32_t> targetInput = targetQue_.DeQue<int32_t>();

        LocalTensor<float> scratch = tmpBuf_.Get<float>();
        const uint32_t slotElements = static_cast<uint32_t>(td_->tmpBufUbSize / sizeof(float));
        __ubuf__ float* loss = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()) + slot * slotElements;
        __ubuf__ D_T* predPtr = reinterpret_cast<__ubuf__ D_T*>(predInput.GetPhyAddr());
        __ubuf__ int32_t* targetPtr = reinterpret_cast<__ubuf__ int32_t*>(targetInput.GetPhyAddr());
        const uint16_t repeat = static_cast<uint16_t>((count + kVlF32 - 1U) / kVlF32);
        if (td_->gamma == 2.0f) {
            asc_vf_call<FocalPreElewiseVf<D_T, 2>>(predPtr, targetPtr, loss, td_->alpha, td_->gamma, count, repeat);
        } else if (td_->gamma == 5.0f) {
            asc_vf_call<FocalPreElewiseVf<D_T, 5>>(predPtr, targetPtr, loss, td_->alpha, td_->gamma, count, repeat);
        } else {
            asc_vf_call<FocalPreElewiseVf<D_T, 0>>(predPtr, targetPtr, loss, td_->alpha, td_->gamma, count, repeat);
        }
        predQue_.FreeTensor(predInput);
        targetQue_.FreeTensor(targetInput);

        if (td_->hasWeight != 0) {
            LocalTensor<D_T> weight = predQue_.AllocTensor<D_T>();
            CopyInTensor(weight, weightGm_, offset, count);
            predQue_.EnQue(weight);
            LocalTensor<D_T> weightInput = predQue_.DeQue<D_T>();
            __ubuf__ D_T* weightPtr = reinterpret_cast<__ubuf__ D_T*>(weightInput.GetPhyAddr());
            asc_vf_call<ApplyWeightVf<D_T>>(weightPtr, loss, count, repeat);
            predQue_.FreeTensor(weightInput);
        }

        const uint32_t padded = static_cast<uint32_t>(td_->rUbFactorAlign);
        if (count < padded) {
            const uint32_t alignedStart = count / 8U * 8U;
            const uint32_t alignedEnd = (count + 7U) / 8U * 8U;
            if (count < alignedEnd) {
                asc_vf_call<ClearHeadPadVf>(loss, alignedStart, count - alignedStart, alignedEnd - alignedStart);
            }
            if (alignedEnd < padded) {
                const uint32_t extension = padded - alignedEnd;
                const uint16_t clearRepeat = static_cast<uint16_t>((extension + kVlF32 - 1U) / kVlF32);
                asc_vf_call<ClearExtensionVf>(loss + alignedEnd, extension, clearRepeat);
            }
        }
    }

    __aicore__ inline void MergeReductionSlots()
    {
        LocalTensor<float> scratch = tmpBuf_.Get<float>();
        __ubuf__ float* first = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
        __ubuf__ float* second = first + td_->tmpBufUbSize / sizeof(float);
        const uint32_t count = static_cast<uint32_t>(td_->rUbFactorAlign);
        const uint16_t repeat = static_cast<uint16_t>((count + kVlF32 - 1U) / kVlF32);
        asc_vf_call<MergeReductionSlotsVf>(first, second, count, repeat);
    }

    __aicore__ inline void ReduceReductionSlot()
    {
        LocalTensor<float> scratch = tmpBuf_.Get<float>();
        LocalTensor<float> destination = scratch[static_cast<int32_t>(td_->tmpBufUbSize / sizeof(float))];
        uint32_t srcShape[2] = {1U, static_cast<uint32_t>(td_->rUbFactorAlign)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(destination, scratch, srcShape, true);
    }

    __aicore__ inline void CacheReductionResult(uint16_t cacheId)
    {
        LocalTensor<float> scratch = tmpBuf_.Get<float>();
        __ubuf__ float* source = reinterpret_cast<__ubuf__ float*>(
            scratch[static_cast<int32_t>(td_->tmpBufUbSize / sizeof(float))].GetPhyAddr());
        __ubuf__ float* cache = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        constexpr uint32_t levelStride = 8U;
        asc_vf_call<DoCachingVf>(source, cache, levelStride,
                                 static_cast<int32_t>(cacheId) * static_cast<int32_t>(levelStride), cacheId);
    }

    __aicore__ inline void ProcessReductionRange(int64_t rStart, int64_t rEnd)
    {
        __ubuf__ float* cache = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        const uint32_t cacheElements = static_cast<uint32_t>(td_->cacheBufUbSize / sizeof(float));
        const uint16_t clearRepeat = static_cast<uint16_t>((cacheElements + kVlF32 - 1U) / kVlF32);
        asc_vf_call<ClearCacheTreeVf>(cache, cacheElements, clearRepeat);

        const int64_t rCount = rEnd - rStart;
        const int64_t bisectionPosition = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(rCount)));
        const int64_t bisectionTail = rCount - bisectionPosition;
        for (int64_t i = 0; i < bisectionTail; ++i) {
            ProcessReductionChunk(rStart + i, 0U);
            ProcessReductionChunk(rStart + i + bisectionPosition, 1U);
            MergeReductionSlots();
            ReduceReductionSlot();
            CacheReductionResult(GetCacheId(i));
        }
        for (int64_t i = bisectionTail; i < bisectionPosition; ++i) {
            ProcessReductionChunk(rStart + i, 0U);
            ReduceReductionSlot();
            CacheReductionResult(GetCacheId(i));
        }
    }

    __aicore__ inline void ProcessReduction() { ProcessReductionRange(0, td_->rLoopCntTotal); }

    __aicore__ inline void Phase1Process()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= td_->usedCoreNum) {
            return;
        }
        const int64_t rGroup = blockIdx % td_->rGroupCnt;
        const int64_t rPerCore = (td_->rLoopCntTotal + td_->rGroupCnt - 1) / td_->rGroupCnt;
        const int64_t rStart = rGroup * rPerCore;
        int64_t rEnd = rStart + rPerCore;
        if (rEnd > td_->rLoopCntTotal) {
            rEnd = td_->rLoopCntTotal;
        }
        if (rStart >= rEnd) {
            return;
        }

        ProcessReductionRange(rStart, rEnd);
        constexpr uint32_t levelStride = 8U;
        const uint64_t bisectionPosition = FindNearestPower2(static_cast<uint64_t>(rEnd - rStart));
        const int32_t rootOffset = static_cast<int32_t>(CalLog2(bisectionPosition) * levelStride);
        LocalTensor<float> cache = cacheBuf_.Get<float>();
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(workspaceGm_[rGroup], cache[rootOffset], params);
    }

    __aicore__ inline void Phase2Process()
    {
        if (GetBlockIdx() != 0) {
            return;
        }

        LocalTensor<float> workspace = predQue_.AllocTensor<float>();
        DataCopyExtParams inParams{};
        inParams.blockCount = static_cast<uint16_t>(td_->rGroupCnt);
        inParams.blockLen = sizeof(float);
        inParams.srcStride = 0;
        inParams.dstStride = 0;
        DataCopyPadExtParams<float> padParams{true, 0, 7, 0.0f};
        DataCopyPad(workspace, workspaceGm_[0], inParams, padParams);
        predQue_.EnQue(workspace);
        LocalTensor<float> workspaceInput = predQue_.DeQue<float>();

        LocalTensor<float> reduced = tmpBuf_.Get<float>();
        uint32_t srcShape[2] = {static_cast<uint32_t>(td_->rGroupCnt), 8U};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(reduced, workspaceInput, srcShape, true);
        predQue_.FreeTensor(workspaceInput);
        LocalTensor<D_T> output = outQue_.AllocTensor<D_T>();
        __ubuf__ float* reducedPtr = reinterpret_cast<__ubuf__ float*>(reduced.GetPhyAddr());
        __ubuf__ D_T* outputPtr = reinterpret_cast<__ubuf__ D_T*>(output.GetPhyAddr());
        const float scale = td_->reductionMode == 2 ? td_->invRTotal : 1.0F;
        asc_vf_call<PostElewiseVf<D_T>>(reducedPtr, outputPtr, scale);
        outQue_.EnQue(output);

        LocalTensor<D_T> scalar = outQue_.DeQue<D_T>();
        DataCopyExtParams outParams{};
        outParams.blockCount = 1;
        outParams.blockLen = sizeof(D_T);
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(yGm_[0], scalar, outParams);
        outQue_.FreeTensor(scalar);
    }

    __aicore__ inline void PostElewiseAndCopyOut()
    {
        constexpr uint32_t levelStride = 8U;
        const uint64_t bisectionPosition = FindNearestPower2(static_cast<uint64_t>(td_->rLoopCntTotal));
        const uint32_t rootOffset = static_cast<uint32_t>(CalLog2(bisectionPosition) * levelStride);
        __ubuf__ float* root = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOffset;
        LocalTensor<D_T> output = outQue_.AllocTensor<D_T>();
        __ubuf__ D_T* outputPtr = reinterpret_cast<__ubuf__ D_T*>(output.GetPhyAddr());
        const float scale = td_->reductionMode == 2 ? td_->invRTotal : 1.0F;
        asc_vf_call<PostElewiseVf<D_T>>(root, outputPtr, scale);
        outQue_.EnQue(output);
        LocalTensor<D_T> scalar = outQue_.DeQue<D_T>();
        DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = sizeof(D_T);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(yGm_[0], scalar, params);
        outQue_.FreeTensor(scalar);
    }

    GlobalTensor<D_T> predGm_;
    GlobalTensor<int32_t> targetGm_;
    GlobalTensor<D_T> weightGm_;
    GlobalTensor<D_T> yGm_;
    GlobalTensor<float> workspaceGm_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> predQue_;
    TQue<QuePosition::VECIN, 1> targetQue_;
    TQue<QuePosition::VECIN, 1> weightQue_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> powerTmpBuf_;
    TBuf<QuePosition::VECCALC> cacheBuf_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    const SigmoidFocalLossTilingData* td_ = nullptr;
    int64_t elewiseTile_ = 0;
};

} // namespace SigmoidFocalLoss

template <typename DType, uint32_t templateType>
using SigmoidFocalLossKernel = SigmoidFocalLoss::Kernel<DType, templateType>;
