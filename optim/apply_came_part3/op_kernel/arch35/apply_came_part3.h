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
constexpr uint32_t FINAL_REDUCTION_ELEMENTS =
    APPLY_CAME_PART3_MAX_CORE_NUM * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
constexpr uint32_t LOCAL_SCALAR_TREE_ELEMENTS = 64;
constexpr uint32_t ROW_REDUCTION_PARTIAL_ELEMENTS = FINAL_REDUCTION_ELEMENTS - LOCAL_SCALAR_TREE_ELEMENTS;
constexpr uint32_t MAX_COLUMN_TILE_ELEMENTS = ROW_REDUCTION_PARTIAL_ELEMENTS * VECTOR_ELEMENTS_FP32;
constexpr uint32_t FP32_EXPONENT_MASK = 0x7F800000U;
constexpr uint32_t FP32_MANTISSA_MASK = 0x007FFFFFU;
static_assert(ROW_REDUCTION_PARTIAL_ELEMENTS >= VECTOR_ELEMENTS_FP32);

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

// Evaluate m * beta1 + hatU * (1 - beta1) as a compensated sum of two FP32
// products. MulAddDst recovers each product residual with one fused operation;
// TwoSum then preserves the addition residual before the final FP32 rounding.
// Keep this helper isolated from the stat path so the three reduction outputs
// retain their existing values and accumulation order.
__simd_callee__ inline void ComputeUpdatedMoment(AscendC::Reg::RegTensor<float>& dstReg,
                                                  AscendC::Reg::RegTensor<float>& momentReg,
                                                  AscendC::Reg::RegTensor<float>& hatUReg,
                                                  float beta1, float oneMinusBeta1,
                                                  AscendC::Reg::MaskReg mask)
{
    AscendC::Reg::RegTensor<float> betaReg;
    AscendC::Reg::RegTensor<float> oneMinusBetaReg;
    AscendC::Reg::RegTensor<float> product0Reg;
    AscendC::Reg::RegTensor<float> product1Reg;
    AscendC::Reg::RegTensor<float> residual0Reg;
    AscendC::Reg::RegTensor<float> residual1Reg;
    AscendC::Reg::RegTensor<float> highReg;
    AscendC::Reg::RegTensor<float> virtualReg;
    AscendC::Reg::RegTensor<float> errorReg;
    AscendC::Reg::RegTensor<float> correctionReg;
    AscendC::Reg::RegTensor<float> temporaryReg;
    AscendC::Reg::MaskReg specialMask;

    AscendC::Reg::Duplicate(betaReg, beta1, mask);
    AscendC::Reg::Duplicate(oneMinusBetaReg, oneMinusBeta1, mask);
    AscendC::Reg::Muls(product0Reg, momentReg, beta1, mask);
    AscendC::Reg::Muls(product1Reg, hatUReg, oneMinusBeta1, mask);

    AscendC::Reg::Muls(residual0Reg, product0Reg, -1.0f, mask);
    AscendC::Reg::MulAddDst(residual0Reg, momentReg, betaReg, mask);
    AscendC::Reg::Muls(residual1Reg, product1Reg, -1.0f, mask);
    AscendC::Reg::MulAddDst(residual1Reg, hatUReg, oneMinusBetaReg, mask);

    AscendC::Reg::Add(highReg, product0Reg, product1Reg, mask);
    AscendC::Reg::Sub(virtualReg, highReg, product0Reg, mask);
    AscendC::Reg::Sub(temporaryReg, highReg, virtualReg, mask);
    AscendC::Reg::Sub(errorReg, product0Reg, temporaryReg, mask);
    AscendC::Reg::Sub(temporaryReg, product1Reg, virtualReg, mask);
    AscendC::Reg::Add(errorReg, errorReg, temporaryReg, mask);
    AscendC::Reg::Add(correctionReg, residual0Reg, residual1Reg, mask);
    AscendC::Reg::Add(correctionReg, correctionReg, errorReg, mask);
    AscendC::Reg::Add(dstReg, highReg, correctionReg, mask);

    // Product residuals are undefined for NaN/Inf. In those cases preserve the
    // original two-product FP32 result and its IEEE classification.
    AscendC::Reg::Sub(temporaryReg, highReg, highReg, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(specialMask, temporaryReg, temporaryReg, mask);
    AscendC::Reg::Select<float>(dstReg, highReg, dstReg, specialMask);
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

__simd_vf__ inline void ZeroFp32Vf(__ubuf__ float* dst, uint32_t count, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> zeroReg;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::Duplicate(zeroReg, 0.0f, mask);
            AscendC::Reg::StoreAlign(dst + offset, zeroReg, mask);
        }
    }
}

// Accumulate full 64-element vectors into 64 independent TwoSum expansions.
// The high/low pair retains the FP32 residual that a plain Add tree discards.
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

        // TwoSum residuals are undefined for non-finite values. Preserve the
        // IEEE high result and clear the residual in that case.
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
                                  __ubuf__ float* statOutput,
                                  __ubuf__ float* rowPartials, uint32_t count, uint16_t repeatTimes,
                                  float inverseClip, float beta1, float oneMinusBeta1, float epsilon)
{
    AscendC::Reg::RegTensor<float> uReg;
    AscendC::Reg::RegTensor<float> momentReg;
    AscendC::Reg::RegTensor<float> hatUReg;
    AscendC::Reg::RegTensor<float> momentOutReg;
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::RegTensor<float> statReg;
    AscendC::Reg::RegTensor<float> partialReg;
    AscendC::Reg::MaskReg oneMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(uReg, u + offset);
            LoadAsFp32<T>(momentReg, moment, offset, mask);
            AscendC::Reg::Muls(hatUReg, uReg, inverseClip, mask);
            if constexpr (WRITE_UPDATED_MOMENT) {
                ComputeUpdatedMoment(momentOutReg, momentReg, hatUReg, beta1, oneMinusBeta1, mask);
            } else {
                AscendC::Reg::Muls(momentOutReg, momentReg, 1.0f, mask);
            }

            // Compute stat = beta1^2 * (hat_u - m_in)^2 + epsilon. Keep the
            // m_out expression above unchanged so only the stat path adopts
            // the algebraic simplification.
            AscendC::Reg::Sub(statReg, hatUReg, momentReg, mask);
            AscendC::Reg::Muls(statReg, statReg, beta1, mask);
            // Square and add epsilon with one fused rounding boundary on arch35.
            AscendC::Reg::Duplicate(tmpReg, epsilon, mask);
            AscendC::Reg::MulAddDst(tmpReg, statReg, statReg, mask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, tmpReg, mask);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                rowPartials + i, partialReg, oneMask);

            AscendC::Reg::StoreAlign(statOutput + offset, tmpReg, mask);
            StoreFromFp32<T>(momentOut, momentOutReg, offset, mask);
        }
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
        ConfigureColumnTree();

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
    }

    __aicore__ inline void Process()
    {
        InitializePartialDestination();
        SyncAll();
        // Each core processes its local rectangle and publishes its tile total.
        const float coreTotal = ProcessLocalRectangle();
        WriteCoreTotal(coreTotal);
        SyncAll();
        // Complete the axis that needs cross-core merging.
        MergePartialResults();
        SyncAll();
        // Core 0 derives the scalar total after both axis sums are complete.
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

    __aicore__ inline bool UseSpatialAxisReduction() const
    {
        // For a one-dimensional input, one axis sum and the total sum are the
        // same scalar. Keep both paths on the same contiguous reduction tree.
        return tiling_->n == 1 || tiling_->m == 1;
    }

    __aicore__ inline bool UseSpatialTotalReduction() const
    {
        // Small five-core rectangles also benefit from preserving producer
        // order; the legacy power-of-two fold pairs core 0 with core 4 first.
        return UseSpatialAxisReduction() || tiling_->usedCoreNum == 5;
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

    __aicore__ inline void ConfigureColumnTree()
    {
        columnTreeLevelCount_ = 1;
        uint64_t coveredRows = 1;
        const uint64_t localRows = static_cast<uint64_t>(rowCount_);
        while (coveredRows < localRows) {
            coveredRows <<= 1U;
            ++columnTreeLevelCount_;
        }
        const int64_t treeSlotCount = columnTreeLevelCount_ + 1;
        const int64_t rawCapacity = tiling_->ubFactor / treeSlotCount;
        columnTileCapacity_ = (rawCapacity / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
        if (columnTileCapacity_ == 0) {
            columnTileCapacity_ = rawCapacity;
        }
        if (columnTileCapacity_ > MAX_COLUMN_TILE_ELEMENTS) {
            columnTileCapacity_ = MAX_COLUMN_TILE_ELEMENTS;
        }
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

    __aicore__ inline void ComputeOneRow(int64_t row, int64_t col, int64_t count)
    {
        const int64_t linearOffset = row * tiling_->m + col;
        LocalTensor<float> uLocal;
        LocalTensor<T> momentLocal;
        CopyIn(linearOffset, count, uLocal, momentLocal);
        uLocal = uQueue_.template DeQue<float>();
        momentLocal = momentQueue_.template DeQue<T>();
        LocalTensor<T> momentOutLocal = momentOutQueue_.template AllocTensor<T>();
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        LocalTensor<float> reductionState = finalReductionBuf_.Get<float>();
        LocalTensor<float> rowPartials = reductionState[LOCAL_SCALAR_TREE_ELEMENTS];

        auto* uAddr = reinterpret_cast<__ubuf__ float*>(uLocal.GetPhyAddr());
        auto* momentAddr = reinterpret_cast<__ubuf__ T*>(momentLocal.GetPhyAddr());
        auto* momentOutAddr = reinterpret_cast<__ubuf__ T*>(momentOutLocal.GetPhyAddr());
        auto* accumulatorAddr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
        auto* rowPartialsAddr = reinterpret_cast<__ubuf__ float*>(rowPartials.GetPhyAddr());
        const uint16_t repeatTimes = RepeatTimes(count);
        if (tiling_->useFirstMoment != 0U) {
            asc_vf_call<ComputeVf<T, true>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, rowPartialsAddr,
                                           static_cast<uint32_t>(count), repeatTimes, inverseClip_, beta1_,
                                           oneMinusBeta1_, epsilon_);
        } else {
            asc_vf_call<ComputeVf<T, false>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, rowPartialsAddr,
                                            static_cast<uint32_t>(count), repeatTimes, inverseClip_, beta1_,
                                            oneMinusBeta1_, epsilon_);
        }
        ReduceFp32ToScalar(rowPartialsAddr, repeatTimes);
        momentOutQueue_.EnQue(momentOutLocal);
        uQueue_.FreeTensor(uLocal);
        momentQueue_.FreeTensor(momentLocal);

        momentOutLocal = momentOutQueue_.template DeQue<T>();
        DataCopyExtParams outParams{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(momentOutGm_[linearOffset], momentOutLocal, outParams);
        momentOutQueue_.FreeTensor(momentOutLocal);
        AccumulateRowPartial(row);
    }

    __aicore__ inline void AccumulateColumnTree(int64_t count, uint64_t rowOrdinal)
    {
        LocalTensor<float> tree = accumulatorBuf_.Get<float>();
        auto* base = reinterpret_cast<__ubuf__ float*>(tree.GetPhyAddr());
        auto* scratch = base;
        uint64_t carry = rowOrdinal;
        int64_t level = 0;
        while ((carry & 1U) != 0U) {
            auto* levelPartial = base + (level + 1) * columnTileCapacity_;
            asc_vf_call<AddFp32Vf>(levelPartial, scratch, static_cast<uint32_t>(count), RepeatTimes(count));
            asc_vf_call<CopyFp32Vf>(scratch, levelPartial, static_cast<uint32_t>(count), RepeatTimes(count));
            carry >>= 1U;
            ++level;
        }
        auto* destination = base + (level + 1) * columnTileCapacity_;
        asc_vf_call<CopyFp32Vf>(destination, scratch, static_cast<uint32_t>(count), RepeatTimes(count));
    }

    __aicore__ inline void FinalizeColumnTree(int64_t count)
    {
        LocalTensor<float> tree = accumulatorBuf_.Get<float>();
        auto* base = reinterpret_cast<__ubuf__ float*>(tree.GetPhyAddr());
        const uint64_t rows = static_cast<uint64_t>(rowCount_);
        int64_t highestLevel = columnTreeLevelCount_ - 1;
        while ((rows & (1ULL << highestLevel)) == 0U) {
            --highestLevel;
        }
        auto* highestPartial = base + (highestLevel + 1) * columnTileCapacity_;
        asc_vf_call<CopyFp32Vf>(base, highestPartial, static_cast<uint32_t>(count), RepeatTimes(count));
        for (int64_t level = highestLevel - 1; level >= 0; --level) {
            if ((rows & (1ULL << level)) != 0U) {
                auto* levelPartial = base + (level + 1) * columnTileCapacity_;
                asc_vf_call<AddFp32Vf>(base, levelPartial, static_cast<uint32_t>(count), RepeatTimes(count));
            }
        }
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

    __aicore__ inline void AccumulateScalarTree(float value, uint64_t ordinal)
    {
        LocalTensor<float> levels = finalReductionBuf_.Get<float>();
        int64_t level = 0;
        uint64_t carry = ordinal;
        while ((carry & 1U) != 0U) {
            value = levels.GetValue(level) + value;
            carry >>= 1U;
            ++level;
        }
        levels.SetValue(level, value);
    }

    __aicore__ inline float FinalizeScalarTree(uint64_t count)
    {
        LocalTensor<float> levels = finalReductionBuf_.Get<float>();
        int64_t highestLevel = 0;
        uint64_t probe = count;
        while ((probe >>= 1U) != 0U) {
            ++highestLevel;
        }
        float total = levels.GetValue(highestLevel);
        for (int64_t level = highestLevel - 1; level >= 0; --level) {
            if ((count & (1ULL << level)) != 0U) {
                total = total + levels.GetValue(level);
            }
        }
        return total;
    }

    __aicore__ inline float ProcessLocalRectangle()
    {
        const int64_t colEnd = colStart_ + colCount_;
        const int64_t rowEnd = rowStart_ + rowCount_;
        uint64_t tileOrdinal = 0;

        // 当前核负责矩形 [rowStart_, rowEnd) x [colStart_, colEnd)。列 tile 放在外层，是因为
        // accumulatorBuf_ 只能容纳一个列段的 scratch 和列归约树，无法常驻完整 M 维列和。
        // 因此先固定 [col, col + count)，再扫描本核所有行，得到这 count 列的局部列和。
        for (int64_t col = colStart_; col < colEnd; col += columnTileCapacity_) {
            const int64_t count = MinCount(colEnd, col, columnTileCapacity_);
            for (int64_t row = rowStart_; row < rowEnd; ++row) {
                // ComputeOneRow 将当前行段的 stat 写到 accumulatorBuf_ 的 scratch 区；下一行会覆盖它。
                // 所以必须立即把当前行 stat 折叠进 ColumnTree。行方向 partial 也在该函数内同步累积。
                ComputeOneRow(row, col, count);
                AccumulateColumnTree(count, static_cast<uint64_t>(row - rowStart_));
            }

            // 扫完所有本地行后，将 ColumnTree 中的各层 partial 合并到 accumulatorBuf_ 首段。
            // 此时 accumulatorBuf_[0:count] 表示当前列 tile 的逐列局部和。
            FinalizeColumnTree(count);
            CopyAccumulatorOut(col, count);

            // 对逐列局部和再求和，得到当前列 tile 的总和，并放入本核的 scalar reduction tree。
            AccumulateScalarTree(ReduceAccumulator(count), tileOrdinal);
            ++tileOrdinal;
        }

        // 合并本核的全部列 tile total，返回当前核负责矩形内所有 stat 的总和。
        return FinalizeScalarTree(tileOrdinal);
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

        if (!UseSpatialAxisReduction()) {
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
            return;
        }

        int64_t active = tiling_->usedCoreNum;
        while (active > 1) {
            const int64_t pairCount = active / 2;
            for (int64_t pair = 0; pair < pairCount; ++pair) {
                const int64_t lowerProducer = 2 * pair;
                const int64_t upperProducer = lowerProducer + 1;
                LoadPartialToAccumulator(lowerProducer, axisOffset, count);
                AddPartialToAccumulator(upperProducer, axisOffset, count);
                StoreAccumulatorPartial(pair, axisOffset, count);
            }
            if ((active & 1) != 0) {
                const int64_t sourceProducer = active - 1;
                LoadPartialToAccumulator(sourceProducer, axisOffset, count);
                StoreAccumulatorPartial(pairCount, axisOffset, count);
            }
            active = pairCount + (active & 1);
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
        if (!UseSpatialAxisReduction()) {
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
            return;
        }

        int64_t active = tiling_->usedCoreNum;
        while (active > 1) {
            const int64_t pairCount = active / 2;
            for (int64_t pair = 0; pair < pairCount; ++pair) {
                const int64_t lowerProducer = 2 * pair;
                const int64_t upperProducer = lowerProducer + 1;
                asc_vf_call<AddFp32Vf>(base + lowerProducer * localStride,
                                       base + upperProducer * localStride,
                                       static_cast<uint32_t>(count), RepeatTimes(count));
                if (pair != lowerProducer) {
                    asc_vf_call<CopyFp32Vf>(base + pair * localStride,
                                            base + lowerProducer * localStride,
                                            static_cast<uint32_t>(count), RepeatTimes(count));
                }
            }
            if ((active & 1) != 0) {
                asc_vf_call<CopyFp32Vf>(base + pairCount * localStride,
                                        base + (active - 1) * localStride,
                                        static_cast<uint32_t>(count), RepeatTimes(count));
            }
            active = pairCount + (active & 1);
        }

        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        asc_vf_call<CopyFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()), base,
                                static_cast<uint32_t>(count), RepeatTimes(count));
        uQueue_.FreeTensor(partials);
    }

    __aicore__ inline void ReduceFp32ToScalar(__ubuf__ float* src, uint32_t elementCount)
    {
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        auto* dst = reinterpret_cast<__ubuf__ float*>(scalar.GetPhyAddr());
        const uint16_t repeatTimes = RepeatTimes(elementCount);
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
    }

    __aicore__ inline float ReduceAccumulator(int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        auto* src = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
        ReduceFp32ToScalar(src, static_cast<uint32_t>(count));
        SyncPipe<HardEvent::V_S>();
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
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

    __aicore__ inline void MergePartialResults()
    {
        const int64_t mergeEnd = mergeStart_ + mergeCount_;
        for (int64_t axisOffset = mergeStart_; axisOffset < mergeEnd; axisOffset += tiling_->ubFactor) {
            const int64_t count = MinCount(mergeEnd, axisOffset, tiling_->ubFactor);
            PairwiseMergePartials(axisOffset, count);
            CopyMergedOutput(axisOffset, count);
        }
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
        // When beta1 is zero, stat reduces to the epsilon term for finite
        // inputs. The completed row sums have already rounded that constant
        // once, so an exact second reduction can introduce a systematic
        // double-rounding shift. Preserve the producer-balanced flat topology
        // used by the local rectangle reduction for this degenerate case.
        if (beta1_ == 0.0f) {
            FinalizeCoreTotal();
            return;
        }

        // sum_u_r is complete after the preceding cross-core barrier. Reduce
        // that canonical row-major projection with FP32 TwoSum expansions so
        // split-row and split-column modes produce sum_u_rc identically.
        LocalTensor<float> state = finalReductionBuf_.Get<float>();
        const int64_t fullCount = (tiling_->n / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
        const int64_t tileCapacity =
            (tiling_->ubFactor / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
        if (fullCount > 0 && tileCapacity > 0) {
            asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()),
                                    2 * VECTOR_ELEMENTS_FP32, 2);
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
            AccumulateTwoSumScalar(value, high, low);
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
                AccumulateTwoSumScalar(input.GetValue(i), high, low);
            }
            mergeInputQueue_.FreeTensor(input);
        }

        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, high + low);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyExtParams outputParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(sumURCGm_, scalar, outputParams);
    }

    __aicore__ inline void FinalizeCoreTotal()
    {
        LocalTensor<float> partials = finalReductionBuf_.Get<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        for (int64_t producer = 0; producer < tiling_->usedCoreNum; ++producer) {
            const int64_t slotOffset = producer * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
            DataCopyPad(partials[slotOffset], workspaceGm_[tiling_->globalPartialOffset + slotOffset], params,
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
        SyncPipe<HardEvent::MTE2_S>();

        int64_t active = tiling_->usedCoreNum;
        if (UseSpatialTotalReduction()) {
            while (active > 1) {
                const int64_t pairCount = active / 2;
                for (int64_t pair = 0; pair < pairCount; ++pair) {
                    const int64_t lowerOffset = (2 * pair) * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    const int64_t upperOffset = (2 * pair + 1) * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    const int64_t destinationOffset = pair * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    partials.SetValue(destinationOffset,
                                      partials.GetValue(lowerOffset) + partials.GetValue(upperOffset));
                }
                if ((active & 1) != 0) {
                    const int64_t sourceOffset = (active - 1) * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    const int64_t destinationOffset = pairCount * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    partials.SetValue(destinationOffset, partials.GetValue(sourceOffset));
                }
                active = pairCount + (active & 1);
            }
        } else {
            while (active > 1) {
                const int64_t half = (active + 1) / 2;
                int64_t foldPoint = 1;
                while (foldPoint < half) {
                    foldPoint <<= 1;
                }
                const int64_t upperCount = active - foldPoint;
                for (int64_t lower = 0; lower < upperCount; ++lower) {
                    const int64_t lowerOffset = lower * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    const int64_t upperOffset = (foldPoint + lower) * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
                    partials.SetValue(lowerOffset,
                                      partials.GetValue(lowerOffset) + partials.GetValue(upperOffset));
                }
                active = foldPoint;
            }
        }

        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, partials.GetValue(0));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyExtParams outputParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(sumURCGm_, scalar, outputParams);
    }

    __aicore__ inline void AccumulateTwoSumScalar(float value, float& high, float& low)
    {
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
    int64_t columnTreeLevelCount_ = 1;
    int64_t columnTileCapacity_ = VECTOR_ELEMENTS_FP32;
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
