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
 * \file apply_came_part3.h
 * \brief ApplyCamePart3 arch35 RegBase kernel.
 */
#ifndef OPS_NN_APPLY_CAME_PART3_H_
#define OPS_NN_APPLY_CAME_PART3_H_

#include <type_traits>

#include "kernel_operator.h"
#include "apply_came_part3_tiling_data.h"

namespace NsApplyCamePart3 {
using namespace AscendC;

constexpr uint32_t VECTOR_ELEMENTS_FP32 = 64;
constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FINAL_REDUCTION_ELEMENTS = 2 * VECTOR_ELEMENTS_FP32;
constexpr uint32_t FP32_EXPONENT_MASK = 0x7F800000U;
constexpr uint32_t FP32_MANTISSA_MASK = 0x007FFFFFU;

// AICore scalar comparisons built with -O3 do not reliably preserve IEEE NaN
// ordering. Inspect the FP32 representation so max(1, NaN) follows the
// documented/A2 reference behavior and selects 1.
__aicore__ inline bool IsNanFp32(float value)
{
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    return ((bits & FP32_EXPONENT_MASK) == FP32_EXPONENT_MASK) && ((bits & FP32_MANTISSA_MASK) != 0U);
}

constexpr AscendC::Reg::CastTrait CAST_B16_TO_FP32 = {AscendC::Reg::RegLayout::ZERO,
                                                       AscendC::Reg::SatMode::UNKNOWN,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait CAST_FP32_TO_B16 = {AscendC::Reg::RegLayout::ZERO,
                                                       AscendC::Reg::SatMode::NO_SAT,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::CAST_RINT};

template <typename T>
__simd_callee__ inline void LoadAsFp32(AscendC::Reg::RegTensor<float>& dst, __ubuf__ T* src, uint32_t offset,
                                       AscendC::Reg::MaskReg mask)
{
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Reg::LoadAlign(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T> srcLow;
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcLow, src + offset);
        AscendC::Reg::Cast<float, T, CAST_B16_TO_FP32>(dst, srcLow, mask);
    }
}

template <typename T>
__simd_callee__ inline void StoreFromFp32(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src, uint32_t offset,
                                          AscendC::Reg::MaskReg mask)
{
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Reg::StoreAlign(dst + offset, src, mask);
    } else {
        AscendC::Reg::RegTensor<T> dstLow;
        AscendC::Reg::Cast<T, float, CAST_FP32_TO_B16>(dstLow, src, mask);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, dstLow, mask);
    }
}

__simd_vf__ inline void ZeroFp32Vf(__ubuf__ float* dst, uint32_t count, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> zero;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::Duplicate(zero, 0.0f, mask);
            AscendC::Reg::StoreAlign(dst + offset, zero, mask);
        }
    }
}

__simd_vf__ inline void AddFp32Vf(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> dstReg;
    AscendC::Reg::RegTensor<float> srcReg;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(dstReg, dst + offset);
            AscendC::Reg::LoadAlign(srcReg, src + offset);
            AscendC::Reg::Add(dstReg, dstReg, srcReg, mask);
            AscendC::Reg::StoreAlign(dst + offset, dstReg, mask);
        }
    }
}

__simd_vf__ inline void CopyFp32Vf(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count,
                                    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> valueReg;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(valueReg, src + offset);
            AscendC::Reg::StoreAlign(dst + offset, valueReg, mask);
        }
    }
}

__simd_vf__ inline void AccumulateTwoSumLanesVf(__ubuf__ float* src, __ubuf__ float* state,
                                                uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> valueReg;
    AscendC::Reg::RegTensor<float> highReg;
    AscendC::Reg::RegTensor<float> lowReg;
    AscendC::Reg::RegTensor<float> nextReg;
    AscendC::Reg::RegTensor<float> virtualHighReg;
    AscendC::Reg::RegTensor<float> errorReg;
    AscendC::Reg::RegTensor<float> correctedLowReg;
    AscendC::Reg::RegTensor<float> normalizedReg;
    AscendC::Reg::RegTensor<float> temporaryReg;
    AscendC::Reg::RegTensor<float> zeroReg;
    AscendC::Reg::MaskReg specialMask;
    AscendC::Reg::MaskReg fullMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

    AscendC::Reg::LoadAlign(highReg, state);
    AscendC::Reg::LoadAlign(lowReg, state + VECTOR_ELEMENTS_FP32);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        AscendC::Reg::LoadAlign(valueReg, src + offset);
        AscendC::Reg::Add(nextReg, highReg, valueReg, fullMask);
        AscendC::Reg::Sub(virtualHighReg, nextReg, highReg, fullMask);
        AscendC::Reg::Sub(temporaryReg, nextReg, virtualHighReg, fullMask);
        AscendC::Reg::Sub(errorReg, highReg, temporaryReg, fullMask);
        AscendC::Reg::Sub(temporaryReg, valueReg, virtualHighReg, fullMask);
        AscendC::Reg::Add(errorReg, errorReg, temporaryReg, fullMask);
        AscendC::Reg::Add(correctedLowReg, lowReg, errorReg, fullMask);
        AscendC::Reg::Add(normalizedReg, nextReg, correctedLowReg, fullMask);
        AscendC::Reg::Sub(temporaryReg, normalizedReg, nextReg, fullMask);
        AscendC::Reg::Sub(lowReg, correctedLowReg, temporaryReg, fullMask);
        // Generic TwoSum produces NaN correction terms for a finite + Inf
        // addition. Preserve the IEEE result in high and clear its correction;
        // NaN and opposite infinities still propagate as NaN through nextReg.
        AscendC::Reg::Sub(temporaryReg, nextReg, nextReg, fullMask);
        AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(specialMask, temporaryReg, temporaryReg, fullMask);
        AscendC::Reg::Duplicate(zeroReg, 0.0f, fullMask);
        AscendC::Reg::Select<float>(highReg, nextReg, normalizedReg, specialMask);
        AscendC::Reg::Select<float>(lowReg, zeroReg, lowReg, specialMask);
    }
    AscendC::Reg::StoreAlign(state, highReg, fullMask);
    AscendC::Reg::StoreAlign(state + VECTOR_ELEMENTS_FP32, lowReg, fullMask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void AccumulateFp32LanesVf(__ubuf__ float* src, __ubuf__ float* state, uint32_t count,
                                               uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> valueReg;
    AscendC::Reg::RegTensor<float> sumReg;
    AscendC::Reg::MaskReg fullMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::LoadAlign(sumReg, state);
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        AscendC::Reg::LoadAlign(valueReg, src + offset);
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(sumReg, sumReg, valueReg, mask);
    }
    AscendC::Reg::StoreAlign(state, sumReg, fullMask);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ReduceFp32Vf(__ubuf__ float* src, __ubuf__ float* dst, uint32_t foldPoint,
                                     uint32_t upperRemain, uint16_t pairedBlocks, uint16_t directStages,
                                     uint16_t genericStages, uint32_t finalCount)
{
    AscendC::Reg::RegTensor<float> lowerReg;
    AscendC::Reg::RegTensor<float> upperReg;
    AscendC::Reg::RegTensor<float> resultReg;
    AscendC::Reg::MaskReg fullMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg upperMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg oneMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();

    // A one-stage fold always contains one vector pair, so keep it in a single
    // canonical hardware loop. Multi-stage folds use the nested hardware-loop
    // form below. Main Scalar makes exactly one of the two stage counts nonzero.
    for (uint16_t stage = 0; stage < directStages; ++stage) {
        upperMask = AscendC::Reg::UpdateMask<float>(upperRemain);
        AscendC::Reg::LoadAlign(lowerReg, src);
        AscendC::Reg::LoadAlign(upperReg, src + foldPoint);
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(lowerReg, lowerReg, upperReg, upperMask);
        AscendC::Reg::StoreAlign(src, lowerReg, fullMask);
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    }

    for (uint16_t stage = 0; stage < genericStages; ++stage) {
        const uint16_t stagePairedBlocks = pairedBlocks;
        for (uint16_t i = 0; i < stagePairedBlocks; ++i) {
            const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
            upperMask = AscendC::Reg::UpdateMask<float>(upperRemain);
            AscendC::Reg::LoadAlign(lowerReg, src + offset);
            AscendC::Reg::LoadAlign(upperReg, src + foldPoint + offset);
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(lowerReg, lowerReg, upperReg,
                                                                           upperMask);
            AscendC::Reg::StoreAlign(src + offset, lowerReg, fullMask);
        }
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        foldPoint >>= 1U;
        upperRemain = foldPoint;
        pairedBlocks = static_cast<uint16_t>(foldPoint / VECTOR_ELEMENTS_FP32);
    }

    AscendC::Reg::MaskReg finalMask = AscendC::Reg::UpdateMask<float>(finalCount);
    AscendC::Reg::LoadAlign(lowerReg, src);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(resultReg, lowerReg, finalMask);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dst, resultReg, oneMask);
}

template <typename T, bool WRITE_UPDATED_MOMENT>
__simd_vf__ inline void ComputeVf(__ubuf__ float* u, __ubuf__ T* moment, __ubuf__ T* momentOut,
                                  __ubuf__ float* colAccumulator, __ubuf__ float* colCorrection,
                                  __ubuf__ float* rowPartial, uint32_t count, uint16_t repeatTimes,
                                  float inverseClip, float beta1, float oneMinusBeta1, float epsilon)
{
    AscendC::Reg::RegTensor<float> uReg;
    AscendC::Reg::RegTensor<float> momentReg;
    AscendC::Reg::RegTensor<float> hatUReg;
    AscendC::Reg::RegTensor<float> updatedMomentReg;
    AscendC::Reg::RegTensor<float> momentOutReg;
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::RegTensor<float> statReg;
    AscendC::Reg::RegTensor<float> accumulatorReg;
    AscendC::Reg::RegTensor<float> correctionReg;
    AscendC::Reg::RegTensor<float> compensatedReg;
    AscendC::Reg::RegTensor<float> nextReg;
    AscendC::Reg::RegTensor<float> partialReg;
    AscendC::Reg::RegTensor<float> rowTotalReg;
    AscendC::Reg::RegTensor<float> rowCorrectionReg;
    AscendC::Reg::RegTensor<float> temporaryReg;
    AscendC::Reg::RegTensor<float> zeroReg;
    AscendC::Reg::MaskReg specialMask;
    AscendC::Reg::MaskReg oneMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(rowTotalReg, 0.0f, oneMask);
    AscendC::Reg::Duplicate(rowCorrectionReg, 0.0f, oneMask);

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(uReg, u + offset);
            LoadAsFp32<T>(momentReg, moment, offset, mask);
            AscendC::Reg::LoadAlign(accumulatorReg, colAccumulator + offset);
            AscendC::Reg::LoadAlign(correctionReg, colCorrection + offset);

            AscendC::Reg::Muls(hatUReg, uReg, inverseClip, mask);
            AscendC::Reg::Muls(updatedMomentReg, momentReg, beta1, mask);
            AscendC::Reg::Muls(tmpReg, hatUReg, oneMinusBeta1, mask);
            AscendC::Reg::Add(updatedMomentReg, updatedMomentReg, tmpReg, mask);
            if constexpr (WRITE_UPDATED_MOMENT) {
                AscendC::Reg::Muls(momentOutReg, updatedMomentReg, 1.0f, mask);
            } else {
                AscendC::Reg::Muls(momentOutReg, momentReg, 1.0f, mask);
            }

            AscendC::Reg::Sub(statReg, hatUReg, updatedMomentReg, mask);
            // dst = src0 * src1 + dst is fused on arch35. Its single rounding
            // avoids accumulating the square/add boundary error in the three
            // reduction outputs.
            AscendC::Reg::Duplicate(tmpReg, epsilon, mask);
            AscendC::Reg::MulAddDst(tmpReg, statReg, statReg, mask);
            AscendC::Reg::Sub(compensatedReg, tmpReg, correctionReg, mask);
            AscendC::Reg::Add(nextReg, accumulatorReg, compensatedReg, mask);
            AscendC::Reg::Sub(correctionReg, nextReg, accumulatorReg, mask);
            AscendC::Reg::Sub(correctionReg, correctionReg, compensatedReg, mask);
            AscendC::Reg::Sub(temporaryReg, nextReg, nextReg, mask);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(specialMask, temporaryReg, temporaryReg, mask);
            AscendC::Reg::Duplicate(zeroReg, 0.0f, mask);
            AscendC::Reg::Select<float>(correctionReg, zeroReg, correctionReg, specialMask);
            AscendC::Reg::Muls(accumulatorReg, nextReg, 1.0f, mask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, tmpReg, mask);
            AscendC::Reg::Sub(compensatedReg, partialReg, rowCorrectionReg, oneMask);
            AscendC::Reg::Add(nextReg, rowTotalReg, compensatedReg, oneMask);
            AscendC::Reg::Sub(rowCorrectionReg, nextReg, rowTotalReg, oneMask);
            AscendC::Reg::Sub(rowCorrectionReg, rowCorrectionReg, compensatedReg, oneMask);
            AscendC::Reg::Sub(temporaryReg, nextReg, nextReg, oneMask);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(specialMask, temporaryReg, temporaryReg, oneMask);
            AscendC::Reg::Duplicate(zeroReg, 0.0f, oneMask);
            AscendC::Reg::Select<float>(rowCorrectionReg, zeroReg, rowCorrectionReg, specialMask);
            AscendC::Reg::Muls(rowTotalReg, nextReg, 1.0f, oneMask);

            AscendC::Reg::StoreAlign(colAccumulator + offset, accumulatorReg, mask);
            AscendC::Reg::StoreAlign(colCorrection + offset, correctionReg, mask);
            StoreFromFp32<T>(momentOut, momentOutReg, offset, mask);
        }
    }
    __VEC_SCOPE__
    {
        AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rowPartial, rowTotalReg,
                                                                                         oneMask);
    }
}

template <typename T>
class ApplyCamePart3Kernel {
public:
    __aicore__ inline ApplyCamePart3Kernel() {}

    __aicore__ inline void Init(GM_ADDR u, GM_ADDR moment, GM_ADDR eps, GM_ADDR beta1, GM_ADDR clipThreshold,
                                GM_ADDR sumSquareU, GM_ADDR globalShape, GM_ADDR momentOut, GM_ADDR sumUR,
                                GM_ADDR sumUC, GM_ADDR sumURC, GM_ADDR workspace,
                                const ApplyCamePart3TilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u));
        momentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(moment));
        momentOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(momentOut));
        sumURGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumUR));
        sumUCGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumUC));
        sumURCGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumURC));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

        pipe_->InitBuffer(uQueue_, 1, tiling_->ubFactor * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(momentQueue_, 1, tiling_->ubFactor * static_cast<int64_t>(sizeof(T)));
        pipe_->InitBuffer(momentOutQueue_, 1, tiling_->ubFactor * static_cast<int64_t>(sizeof(T)));
        pipe_->InitBuffer(mergeInputQueue_, 1, tiling_->ubFactor * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(accumulatorBuf_, tiling_->ubFactor * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(scalarBuf_, UB_BLOCK_BYTES);
        pipe_->InitBuffer(finalReductionBuf_, FINAL_REDUCTION_ELEMENTS * static_cast<int64_t>(sizeof(float)));

        epsilon_ = LoadFp32Scalar(eps);
        beta1_ = LoadFp32Scalar(beta1);
        const float clip = LoadFp32Scalar(clipThreshold);
        const float square = LoadFp32Scalar(sumSquareU);
        float globalN = static_cast<float>(tiling_->n);
        float globalM = static_cast<float>(tiling_->m);
        if (tiling_->hasGlobalShape != 0U) {
            LoadGlobalShape(globalShape, globalN, globalM);
        }
        const float scale = square / (globalN * globalM) / clip;
        float maxValue = 1.0f;
        if (!IsNanFp32(scale) && scale > 1.0f) {
            maxValue = scale;
        }
        inverseClip_ = 1.0f / maxValue;
        oneMinusBeta1_ = 1.0f - beta1_;

        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_ROW) {
            rowStart_ = blockIdx_ * tiling_->splitFactor;
            rowCount_ = MinCount(tiling_->n, rowStart_, tiling_->splitFactor);
            colStart_ = 0;
            colCount_ = tiling_->m;
            mergeAxisSize_ = tiling_->m;
        } else {
            rowStart_ = 0;
            rowCount_ = tiling_->n;
            colStart_ = blockIdx_ * tiling_->splitFactor;
            colCount_ = MinCount(tiling_->m, colStart_, tiling_->splitFactor);
            mergeAxisSize_ = tiling_->n;
        }
        mergeStart_ = blockIdx_ * tiling_->mergeFactor;
        mergeCount_ = MinCount(mergeAxisSize_, mergeStart_, tiling_->mergeFactor);

    }

    __aicore__ inline void Process()
    {
        InitializePartialDestination();
        SyncAll();
        ProcessLocalRectangle();
        SyncAll();
        const float coreTotal = MergePartialResults();
        WriteCoreTotal(coreTotal);
        SyncAll();
        if (blockIdx_ == 0) {
            FinalizeTotal();
        }
    }

private:
    __aicore__ inline int64_t MinCount(int64_t total, int64_t start, int64_t maximum) const
    {
        const int64_t remain = total - start;
        if (remain <= 0) {
            return 0;
        }
        return remain > maximum ? maximum : remain;
    }

    __aicore__ inline uint16_t RepeatTimes(int64_t count) const
    {
        return static_cast<uint16_t>((count + VECTOR_ELEMENTS_FP32 - 1) / VECTOR_ELEMENTS_FP32);
    }

    template <HardEvent EVENT>
    __aicore__ inline void SyncPipe()
    {
        event_t eventId = static_cast<event_t>(pipe_->FetchEventID(EVENT));
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
    }

    __aicore__ inline float LoadFp32Scalar(GM_ADDR address)
    {
        GlobalTensor<float> scalarGm;
        scalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address), 1);
        LocalTensor<float> scalarLocal = scalarBuf_.Get<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(scalarLocal, scalarGm, params, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SyncPipe<HardEvent::MTE2_S>();
        return scalarLocal.GetValue(0);
    }

    __aicore__ inline void LoadGlobalShape(GM_ADDR address, float& globalN, float& globalM)
    {
        GlobalTensor<int64_t> shapeGm;
        shapeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(address), 2);
        LocalTensor<int64_t> shapeLocal = scalarBuf_.Get<int64_t>();
        DataCopyExtParams params{1, static_cast<uint32_t>(2 * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(shapeLocal, shapeGm, params, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        SyncPipe<HardEvent::MTE2_S>();
        globalN = static_cast<float>(shapeLocal.GetValue(0));
        globalM = static_cast<float>(shapeLocal.GetValue(1));
    }

    __aicore__ inline void InitializePartialDestination()
    {
        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_ROW) {
            if (rowCount_ > 0) {
                GlobalTensor<float> initGm = sumURGm_[rowStart_];
                InitGlobalMemory(initGm, rowCount_, 0.0f);
            }
        } else {
            GlobalTensor<float> initGm = workspaceGm_[blockIdx_ * tiling_->partialStride];
            InitGlobalMemory(initGm, tiling_->partialStride, 0.0f);
        }
    }

    __aicore__ inline void ZeroAccumulator(int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()),
                                static_cast<uint32_t>(count), RepeatTimes(count));
    }

    __aicore__ inline void CopyIn(int64_t linearOffset, int64_t count, LocalTensor<float>& uLocal,
                                  LocalTensor<T>& momentLocal)
    {
        uLocal = uQueue_.template AllocTensor<float>();
        momentLocal = momentQueue_.template AllocTensor<T>();
        DataCopyExtParams uParams{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyExtParams mParams{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(uLocal, uGm_[linearOffset], uParams, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        DataCopyPad(momentLocal, momentGm_[linearOffset], mParams, DataCopyPadExtParams<T>{false, 0, 0, T(0)});
        uQueue_.EnQue(uLocal);
        momentQueue_.EnQue(momentLocal);
    }

    __aicore__ inline void AccumulateRowPartial(int64_t row)
    {
        LocalTensor<float> rowPartial = scalarBuf_.Get<float>();
        SyncPipe<HardEvent::V_MTE3>();
        SetAtomicAdd<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_ROW) {
            DataCopyPad(sumURGm_[row], rowPartial, params);
        } else {
            DataCopyPad(workspaceGm_[blockIdx_ * tiling_->partialStride + row], rowPartial, params);
        }
        SetAtomicNone();
        SyncPipe<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ComputeOneRow(int64_t row, int64_t col, int64_t count,
                                         LocalTensor<float>& colCorrection)
    {
        const int64_t linearOffset = row * tiling_->m + col;
        LocalTensor<float> uLocal;
        LocalTensor<T> momentLocal;
        CopyIn(linearOffset, count, uLocal, momentLocal);
        uLocal = uQueue_.template DeQue<float>();
        momentLocal = momentQueue_.template DeQue<T>();
        LocalTensor<T> momentOutLocal = momentOutQueue_.template AllocTensor<T>();
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        LocalTensor<float> rowPartial = scalarBuf_.Get<float>();

        auto* uAddr = reinterpret_cast<__ubuf__ float*>(uLocal.GetPhyAddr());
        auto* momentAddr = reinterpret_cast<__ubuf__ T*>(momentLocal.GetPhyAddr());
        auto* momentOutAddr = reinterpret_cast<__ubuf__ T*>(momentOutLocal.GetPhyAddr());
        auto* accumulatorAddr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
        auto* correctionAddr = reinterpret_cast<__ubuf__ float*>(colCorrection.GetPhyAddr());
        auto* rowPartialAddr = reinterpret_cast<__ubuf__ float*>(rowPartial.GetPhyAddr());
        if (tiling_->useFirstMoment != 0U) {
            asc_vf_call<ComputeVf<T, true>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, correctionAddr,
                                            rowPartialAddr, static_cast<uint32_t>(count), RepeatTimes(count),
                                            inverseClip_, beta1_, oneMinusBeta1_, epsilon_);
        } else {
            asc_vf_call<ComputeVf<T, false>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, correctionAddr,
                                             rowPartialAddr, static_cast<uint32_t>(count), RepeatTimes(count),
                                             inverseClip_, beta1_, oneMinusBeta1_, epsilon_);
        }
        momentOutQueue_.EnQue(momentOutLocal);
        uQueue_.FreeTensor(uLocal);
        momentQueue_.FreeTensor(momentLocal);

        momentOutLocal = momentOutQueue_.template DeQue<T>();
        DataCopyExtParams outParams{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(momentOutGm_[linearOffset], momentOutLocal, outParams);
        momentOutQueue_.FreeTensor(momentOutLocal);
        AccumulateRowPartial(row);
    }

    __aicore__ inline void CopyAccumulatorOut(int64_t col, int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_ROW) {
            DataCopyPad(workspaceGm_[blockIdx_ * tiling_->partialStride + col], accumulator, params);
        } else {
            DataCopyPad(sumUCGm_[col], accumulator, params);
        }
        SyncPipe<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ProcessLocalRectangle()
    {
        const int64_t colEnd = colStart_ + colCount_;
        const int64_t rowEnd = rowStart_ + rowCount_;
        for (int64_t col = colStart_; col < colEnd; col += tiling_->ubFactor) {
            const int64_t count = MinCount(colEnd, col, tiling_->ubFactor);
            ZeroAccumulator(count);
            LocalTensor<float> correction = mergeInputQueue_.template AllocTensor<float>();
            asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(correction.GetPhyAddr()),
                                    static_cast<uint32_t>(count), RepeatTimes(count));
            for (int64_t row = rowStart_; row < rowEnd; ++row) {
                ComputeOneRow(row, col, count, correction);
            }
            CopyAccumulatorOut(col, count);
            mergeInputQueue_.FreeTensor(correction);
        }
    }

    __aicore__ inline void LoadPartialToAccumulator(int64_t producer, int64_t axisOffset, int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(accumulator, workspaceGm_[producer * tiling_->partialStride + axisOffset], params,
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SyncPipe<HardEvent::MTE2_V>();
    }

    __aicore__ inline void AddPartialToAccumulator(int64_t producer, int64_t axisOffset, int64_t count)
    {
        LocalTensor<float> input = mergeInputQueue_.template AllocTensor<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(input, workspaceGm_[producer * tiling_->partialStride + axisOffset], params,
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        mergeInputQueue_.EnQue(input);
        input = mergeInputQueue_.template DeQue<float>();
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        asc_vf_call<AddFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float*>(input.GetPhyAddr()),
                               static_cast<uint32_t>(count), RepeatTimes(count));
        mergeInputQueue_.FreeTensor(input);
    }

    __aicore__ inline void StoreAccumulatorPartial(int64_t producer, int64_t axisOffset, int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(workspaceGm_[producer * tiling_->partialStride + axisOffset], accumulator, params);
        SyncPipe<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void PairwiseMergePartials(int64_t axisOffset, int64_t count)
    {
        const int64_t localStride =
            ((count + APPLY_CAME_PART3_WS_SLOT_ELEMENTS - 1) / APPLY_CAME_PART3_WS_SLOT_ELEMENTS) *
            APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
        if (tiling_->usedCoreNum * localStride <= tiling_->ubFactor) {
            PairwiseMergePartialsInUb(axisOffset, count, localStride);
            return;
        }

        int64_t active = tiling_->usedCoreNum;
        while (active > 1) {
            const int64_t half = (active + 1) / 2;
            int64_t foldPoint = 1;
            while (foldPoint < half) {
                foldPoint <<= 1;
            }
            const int64_t upperCount = active - foldPoint;
            for (int64_t lower = 0; lower < upperCount; ++lower) {
                LoadPartialToAccumulator(lower, axisOffset, count);
                AddPartialToAccumulator(foldPoint + lower, axisOffset, count);
                StoreAccumulatorPartial(lower, axisOffset, count);
            }
            active = foldPoint;
        }
        LoadPartialToAccumulator(0, axisOffset, count);
    }

    __aicore__ inline void PairwiseMergePartialsInUb(int64_t axisOffset, int64_t count, int64_t localStride)
    {
        LocalTensor<float> partials = uQueue_.template AllocTensor<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        for (int64_t producer = 0; producer < tiling_->usedCoreNum; ++producer) {
            DataCopyPad(partials[producer * localStride],
                        workspaceGm_[producer * tiling_->partialStride + axisOffset], params,
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
        uQueue_.EnQue(partials);
        partials = uQueue_.template DeQue<float>();

        auto* base = reinterpret_cast<__ubuf__ float*>(partials.GetPhyAddr());
        int64_t active = tiling_->usedCoreNum;
        while (active > 1) {
            const int64_t half = (active + 1) / 2;
            int64_t foldPoint = 1;
            while (foldPoint < half) {
                foldPoint <<= 1;
            }
            const int64_t upperCount = active - foldPoint;
            for (int64_t lower = 0; lower < upperCount; ++lower) {
                asc_vf_call<AddFp32Vf>(base + lower * localStride,
                                       base + (foldPoint + lower) * localStride,
                                       static_cast<uint32_t>(count), RepeatTimes(count));
            }
            active = foldPoint;
        }

        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        asc_vf_call<CopyFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()), base,
                                static_cast<uint32_t>(count), RepeatTimes(count));
        uQueue_.FreeTensor(partials);
    }

    __aicore__ inline float ReduceAccumulator(int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        auto* src = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
        auto* dst = reinterpret_cast<__ubuf__ float*>(scalar.GetPhyAddr());
        const uint32_t elementCount = static_cast<uint32_t>(count);
        const uint16_t repeatTimes = RepeatTimes(count);
        const uint32_t folded = static_cast<uint32_t>(repeatTimes > 1U);
        const uint32_t stageSource = (static_cast<uint32_t>(repeatTimes) - 1U) | 1U;
        const uint16_t foldStages = static_cast<uint16_t>(
            (32U - static_cast<uint32_t>(__builtin_clz(stageSource))) * folded);
        const uint16_t directStages = static_cast<uint16_t>(foldStages == 1U);
        const uint16_t genericStages =
            static_cast<uint16_t>(foldStages * static_cast<uint16_t>(foldStages > 1U));
        const uint32_t foldPoint = VECTOR_ELEMENTS_FP32 << (static_cast<uint32_t>(foldStages) - folded);
        const uint32_t upperRemain = elementCount * folded - foldPoint * folded;
        const uint16_t pairedBlocks = RepeatTimes(upperRemain);
        const uint32_t finalCount = elementCount * (1U - folded) + VECTOR_ELEMENTS_FP32 * folded;
        asc_vf_call<ReduceFp32Vf>(src, dst, foldPoint, upperRemain, pairedBlocks, directStages, genericStages,
                                  finalCount);
        SyncPipe<HardEvent::V_S>();
        return scalar.GetValue(0);
    }

    __aicore__ inline void CopyMergedOutput(int64_t axisOffset, int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_ROW) {
            DataCopyPad(sumUCGm_[axisOffset], accumulator, params);
        } else {
            DataCopyPad(sumURGm_[axisOffset], accumulator, params);
        }
        SyncPipe<HardEvent::MTE3_V>();
    }

    __aicore__ inline float MergePartialResults()
    {
        float coreTotal = 0.0f;
        const int64_t mergeEnd = mergeStart_ + mergeCount_;
        for (int64_t axisOffset = mergeStart_; axisOffset < mergeEnd; axisOffset += tiling_->ubFactor) {
            const int64_t count = MinCount(mergeEnd, axisOffset, tiling_->ubFactor);
            PairwiseMergePartials(axisOffset, count);
            CopyMergedOutput(axisOffset, count);
            coreTotal += ReduceAccumulator(count);
        }
        return coreTotal;
    }

    __aicore__ inline void WriteCoreTotal(float value)
    {
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, value);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(workspaceGm_[tiling_->globalPartialOffset +
                                 blockIdx_ * APPLY_CAME_PART3_WS_SLOT_ELEMENTS],
                    scalar, params);
        SyncPipe<HardEvent::MTE3_S>();
    }

    __aicore__ inline void FinalizeTotal()
    {
        // For a small number of very wide rows, summing the completed row
        // outputs introduces a second rounding after each full-row reduction.
        // An explicit balanced fold over the (at most 63) row totals stays
        // closer to the flat GPU reduction without carrying a compensation
        // vector through the merge.
        if (tiling_->splitMode == APPLY_CAME_PART3_SPLIT_COL &&
            tiling_->n < VECTOR_ELEMENTS_FP32 && tiling_->m > VECTOR_ELEMENTS_FP32) {
            FinalizeSmallRowTotal();
            return;
        }
        // With a single column, sum_u_r contains the original element values,
        // so retaining the TwoSum residual tracks the GPU flat reduction more
        // closely. The 32-column and large-column paths cover reduction shapes
        // where the residual also avoids a final FP32 midpoint crossing.
        if (tiling_->m == 1 || tiling_->m == VECTOR_ELEMENTS_FP32 / 2 ||
            tiling_->m >= VECTOR_ELEMENTS_FP32) {
            FinalizeTotalTwoSum();
            return;
        }
        // Keep 64 independent lane sums and finish with the hardware tree
        // reduction. This matches the broad topology of the GPU flat sum and,
        // unlike an exact TwoSum over already-rounded row outputs, avoids a
        // systematic double-rounding shift at an FP32 midpoint.
        LocalTensor<float> state = finalReductionBuf_.Get<float>();
        asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                VECTOR_ELEMENTS_FP32, 1);
        const int64_t tileCapacity = tiling_->ubFactor;
        for (int64_t offset = 0; offset < tiling_->n; offset += tileCapacity) {
            const int64_t count = MinCount(tiling_->n, offset, tileCapacity);
            LocalTensor<float> input = mergeInputQueue_.template AllocTensor<float>();
            DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
            DataCopyPad(input, sumURGm_[offset], params, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            mergeInputQueue_.EnQue(input);
            input = mergeInputQueue_.template DeQue<float>();
            asc_vf_call<AccumulateFp32LanesVf>(reinterpret_cast<__ubuf__ float*>(input.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                                static_cast<uint32_t>(count), RepeatTimes(count));
            mergeInputQueue_.FreeTensor(input);
        }

        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        asc_vf_call<ReduceFp32Vf>(reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(scalar.GetPhyAddr()),
                                  VECTOR_ELEMENTS_FP32, 0U, 0U, 0U, 0U, VECTOR_ELEMENTS_FP32);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyExtParams outputParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(sumURCGm_, scalar, outputParams);
    }

    __aicore__ inline void FinalizeSmallRowTotal()
    {
        LocalTensor<float> partials = finalReductionBuf_.Get<float>();
        DataCopyExtParams params{
            1, static_cast<uint32_t>(tiling_->n * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(partials, sumURGm_, params,
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SyncPipe<HardEvent::MTE2_S>();

        const int64_t groupCount =
            (tiling_->n + tiling_->mergeFactor - 1) / tiling_->mergeFactor;
        for (int64_t group = 0; group < groupCount; ++group) {
            const int64_t groupStart = group * tiling_->mergeFactor;
            int64_t active = MinCount(tiling_->n, groupStart, tiling_->mergeFactor);
            while (active > 1) {
                const int64_t half = (active + 1) / 2;
                int64_t foldPoint = 1;
                while (foldPoint < half) {
                    foldPoint <<= 1;
                }
                const int64_t upperCount = active - foldPoint;
                for (int64_t lower = 0; lower < upperCount; ++lower) {
                    const int64_t lowerOffset = groupStart + lower;
                    partials.SetValue(lowerOffset,
                                      partials.GetValue(lowerOffset) +
                                      partials.GetValue(groupStart + foldPoint + lower));
                }
                active = foldPoint;
            }
            partials.SetValue(group, partials.GetValue(groupStart));
        }

        int64_t active = groupCount;
        while (active > 1) {
            const int64_t half = (active + 1) / 2;
            int64_t foldPoint = 1;
            while (foldPoint < half) {
                foldPoint <<= 1;
            }
            const int64_t upperCount = active - foldPoint;
            for (int64_t lower = 0; lower < upperCount; ++lower) {
                partials.SetValue(lower, partials.GetValue(lower) + partials.GetValue(foldPoint + lower));
            }
            active = foldPoint;
        }

        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, partials.GetValue(0));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyExtParams outputParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(sumURCGm_, scalar, outputParams);
    }

    __aicore__ inline void FinalizeTotalTwoSum()
    {
        // sum_u_r is complete after the preceding cross-core barrier. Accumulate
        // full vectors into 64 independent TwoSum expansions, then combine the
        // lanes with the same expansion. The scalar tail is bounded by 63 values,
        // so core 0 no longer serializes over the full row count.
        LocalTensor<float> state = finalReductionBuf_.Get<float>();
        const int64_t fullCount = (tiling_->n / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
        const int64_t tileCapacity =
            (tiling_->ubFactor / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
        if (fullCount > 0 && tileCapacity > 0) {
            asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                    FINAL_REDUCTION_ELEMENTS, 2);
            for (int64_t offset = 0; offset < fullCount; offset += tileCapacity) {
                const int64_t count = MinCount(fullCount, offset, tileCapacity);
                LocalTensor<float> input = mergeInputQueue_.template AllocTensor<float>();
                DataCopyExtParams params{
                    1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
                DataCopyPad(input, sumURGm_[offset], params, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                mergeInputQueue_.EnQue(input);
                input = mergeInputQueue_.template DeQue<float>();
                asc_vf_call<AccumulateTwoSumLanesVf>(reinterpret_cast<__ubuf__ float*>(input.GetPhyAddr()),
                                                      reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                                      RepeatTimes(count));
                mergeInputQueue_.FreeTensor(input);
            }
        }

        float high = 0.0f;
        float low = 0.0f;
        SyncPipe<HardEvent::V_S>();
        const int64_t laneCount = fullCount > 0 && tileCapacity > 0 ? VECTOR_ELEMENTS_FP32 : 0;
        for (int64_t i = 0; i < laneCount; ++i) {
            const float laneHigh = state.GetValue(i);
            const float laneLow = state.GetValue(VECTOR_ELEMENTS_FP32 + i);
            float value = laneHigh + laneLow;
            const float laneSelfDifference = laneHigh - laneHigh;
            if (laneHigh != laneHigh || laneSelfDifference != 0.0f) {
                value = laneHigh;
            }
            const float next = high + value;
            const float virtualHigh = next - high;
            const float error = (high - (next - virtualHigh)) + (value - virtualHigh);
            const float correctedLow = low + error;
            const float normalized = next + correctedLow;
            low = correctedLow - (normalized - next);
            high = normalized;
            const float selfDifference = next - next;
            if (next != next || selfDifference != 0.0f) {
                high = next;
                low = 0.0f;
            }
        }

        const int64_t tailOffset = laneCount == 0 ? 0 : fullCount;
        for (int64_t offset = tailOffset; offset < tiling_->n; offset += tiling_->ubFactor) {
            const int64_t count = MinCount(tiling_->n, offset, tiling_->ubFactor);
            LocalTensor<float> input = mergeInputQueue_.template AllocTensor<float>();
            DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
            DataCopyPad(input, sumURGm_[offset], params, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            mergeInputQueue_.EnQue(input);
            input = mergeInputQueue_.template DeQue<float>();
            SyncPipe<HardEvent::MTE2_S>();
            for (int64_t i = 0; i < count; ++i) {
                const float value = input.GetValue(i);
                const float next = high + value;
                const float virtualHigh = next - high;
                const float error = (high - (next - virtualHigh)) + (value - virtualHigh);
                const float correctedLow = low + error;
                const float normalized = next + correctedLow;
                low = correctedLow - (normalized - next);
                high = normalized;
                const float selfDifference = next - next;
                if (next != next || selfDifference != 0.0f) {
                    high = next;
                    low = 0.0f;
                }
            }
            mergeInputQueue_.FreeTensor(input);
        }
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, high + low);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyExtParams outParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(sumURCGm_, scalar, outParams);
    }

private:
    const ApplyCamePart3TilingData* tiling_ = nullptr;
    TPipe* pipe_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t rowStart_ = 0;
    int64_t rowCount_ = 0;
    int64_t colStart_ = 0;
    int64_t colCount_ = 0;
    int64_t mergeAxisSize_ = 0;
    int64_t mergeStart_ = 0;
    int64_t mergeCount_ = 0;
    float epsilon_ = 0.0f;
    float beta1_ = 0.0f;
    float oneMinusBeta1_ = 1.0f;
    float inverseClip_ = 1.0f;

    GlobalTensor<float> uGm_;
    GlobalTensor<T> momentGm_;
    GlobalTensor<T> momentOutGm_;
    GlobalTensor<float> sumURGm_;
    GlobalTensor<float> sumUCGm_;
    GlobalTensor<float> sumURCGm_;
    GlobalTensor<float> workspaceGm_;

    TQue<QuePosition::VECIN, 1> uQueue_;
    TQue<QuePosition::VECIN, 1> momentQueue_;
    TQue<QuePosition::VECOUT, 1> momentOutQueue_;
    TQue<QuePosition::VECIN, 1> mergeInputQueue_;
    TBuf<QuePosition::VECCALC> accumulatorBuf_;
    TBuf<QuePosition::VECCALC> scalarBuf_;
    TBuf<QuePosition::VECCALC> finalReductionBuf_;
};

} // namespace NsApplyCamePart3

#endif // OPS_NN_APPLY_CAME_PART3_H_
