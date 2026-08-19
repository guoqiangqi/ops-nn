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
constexpr uint32_t FINAL_PARTIAL_ELEMENTS = APPLY_CAME_PART3_MAX_CORE_NUM * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;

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

__simd_vf__ inline void KahanAddFp32Vf(__ubuf__ float* sum, __ubuf__ float* compensation, __ubuf__ float* src,
                                       uint32_t count, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> sumReg;
    AscendC::Reg::RegTensor<float> compensationReg;
    AscendC::Reg::RegTensor<float> srcReg;
    AscendC::Reg::RegTensor<float> correctedReg;
    AscendC::Reg::RegTensor<float> nextSumReg;
    AscendC::Reg::RegTensor<float> deltaReg;
    AscendC::Reg::RegTensor<float> nextCompensationReg;
    AscendC::Reg::RegTensor<float> zeroReg;
    AscendC::Reg::MaskReg validCompensationMask;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(sumReg, sum + offset);
            AscendC::Reg::LoadAlign(compensationReg, compensation + offset);
            AscendC::Reg::LoadAlign(srcReg, src + offset);
            AscendC::Reg::Sub(correctedReg, srcReg, compensationReg, mask);
            AscendC::Reg::Add(nextSumReg, sumReg, correctedReg, mask);
            AscendC::Reg::Sub(deltaReg, nextSumReg, sumReg, mask);
            AscendC::Reg::Sub(nextCompensationReg, deltaReg, correctedReg, mask);
            // Kahan's (inf - inf) compensation is NaN. Clear only that compensation so
            // an infinite running sum keeps the operator's original IEEE behavior.
            AscendC::Reg::Duplicate(zeroReg, 0.0f, mask);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(validCompensationMask, nextCompensationReg,
                                                                nextCompensationReg, mask);
            AscendC::Reg::Select(nextCompensationReg, nextCompensationReg, zeroReg, validCompensationMask);
            AscendC::Reg::StoreAlign(compensation + offset, nextCompensationReg, mask);
            AscendC::Reg::StoreAlign(sum + offset, nextSumReg, mask);
        }
    }
}

__simd_vf__ inline void ReduceFp32Vf(__ubuf__ float* src, __ubuf__ float* dst, uint32_t count,
                                     uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> srcReg;
    AscendC::Reg::RegTensor<float> partialReg;
    AscendC::Reg::RegTensor<float> totalReg;
    AscendC::Reg::MaskReg oneMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(totalReg, 0.0f, oneMask);
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(srcReg, src + offset);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, srcReg, mask);
            AscendC::Reg::Add(totalReg, totalReg, partialReg, oneMask);
        }
    }
    __VEC_SCOPE__
    {
        AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dst, totalReg, oneMask);
    }
}

template <typename T, bool WRITE_UPDATED_MOMENT>
__simd_vf__ inline void ComputeVf(__ubuf__ float* u, __ubuf__ T* moment, __ubuf__ T* momentOut,
                                  __ubuf__ float* colAccumulator, __ubuf__ float* rowPartial, uint32_t count,
                                  uint16_t repeatTimes, float inverseClip, float beta1, float oneMinusBeta1,
                                  float epsilon)
{
    AscendC::Reg::RegTensor<float> uReg;
    AscendC::Reg::RegTensor<float> momentReg;
    AscendC::Reg::RegTensor<float> hatUReg;
    AscendC::Reg::RegTensor<float> updatedMomentReg;
    AscendC::Reg::RegTensor<float> momentOutReg;
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::RegTensor<float> statReg;
    AscendC::Reg::RegTensor<float> accumulatorReg;
    AscendC::Reg::RegTensor<float> partialReg;
    AscendC::Reg::RegTensor<float> rowTotalReg;
    AscendC::Reg::MaskReg oneMask =
        AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(rowTotalReg, 0.0f, oneMask);

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * VECTOR_ELEMENTS_FP32;
        __VEC_SCOPE__
        {
            AscendC::Reg::LoadAlign(uReg, u + offset);
            LoadAsFp32<T>(momentReg, moment, offset, mask);
            AscendC::Reg::LoadAlign(accumulatorReg, colAccumulator + offset);

            AscendC::Reg::Muls(hatUReg, uReg, inverseClip, mask);
            AscendC::Reg::Muls(updatedMomentReg, momentReg, beta1, mask);
            AscendC::Reg::Muls(tmpReg, hatUReg, oneMinusBeta1, mask);
            AscendC::Reg::Add(updatedMomentReg, updatedMomentReg, tmpReg, mask);
            if constexpr (WRITE_UPDATED_MOMENT) {
                AscendC::Reg::Muls(momentOutReg, updatedMomentReg, 1.0f, mask);
            } else {
                AscendC::Reg::Muls(momentOutReg, momentReg, 1.0f, mask);
            }

            // Algebraically, hatU - (beta1 * moment + (1 - beta1) * hatU)
            // is beta1 * (hatU - moment). Forming the difference directly avoids
            // two rounded weighted terms followed by cancellation in the reduction input.
            AscendC::Reg::Sub(statReg, hatUReg, momentReg, mask);
            AscendC::Reg::Muls(statReg, statReg, beta1, mask);
            AscendC::Reg::Mul(statReg, statReg, statReg, mask);
            AscendC::Reg::Adds(statReg, statReg, epsilon, mask);
            AscendC::Reg::Add(accumulatorReg, accumulatorReg, statReg, mask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, statReg, mask);
            AscendC::Reg::Add(rowTotalReg, rowTotalReg, partialReg, oneMask);

            AscendC::Reg::StoreAlign(colAccumulator + offset, accumulatorReg, mask);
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
        pipe_->InitBuffer(compensationBuf_, tiling_->ubFactor * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(scalarBuf_, UB_BLOCK_BYTES);
        pipe_->InitBuffer(finalPartialBuf_, FINAL_PARTIAL_ELEMENTS * static_cast<int64_t>(sizeof(float)));

        epsilon_ = LoadFp32Scalar(eps);
        beta1_ = LoadFp32Scalar(beta1);
        const float clip = LoadFp32Scalar(clipThreshold);
        const float square = LoadFp32Scalar(sumSquareU);
        float globalN = static_cast<float>(tiling_->n);
        float globalM = static_cast<float>(tiling_->m);
        if (tiling_->hasGlobalShape != 0U) {
            LoadGlobalShape(globalShape, globalN, globalM);
        }
        float maxValue = 1.0f;
        // Match the A2 reference for the zero-threshold boundary without
        // relying on target-specific NaN comparison behavior.
        if (clip == 0.0f) {
            inverseClip_ = square == 0.0f ? 1.0f : 0.0f;
        } else {
            const float scale = square / (globalN * globalM) / clip;
            if (scale > 1.0f) {
                maxValue = scale;
            }
            inverseClip_ = 1.0f / maxValue;
        }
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

    __aicore__ inline void ZeroCompensation(int64_t count)
    {
        LocalTensor<float> compensation = compensationBuf_.Get<float>();
        asc_vf_call<ZeroFp32Vf>(reinterpret_cast<__ubuf__ float*>(compensation.GetPhyAddr()),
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
        LocalTensor<float> rowPartial = scalarBuf_.Get<float>();

        auto* uAddr = reinterpret_cast<__ubuf__ float*>(uLocal.GetPhyAddr());
        auto* momentAddr = reinterpret_cast<__ubuf__ T*>(momentLocal.GetPhyAddr());
        auto* momentOutAddr = reinterpret_cast<__ubuf__ T*>(momentOutLocal.GetPhyAddr());
        auto* accumulatorAddr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
        auto* rowPartialAddr = reinterpret_cast<__ubuf__ float*>(rowPartial.GetPhyAddr());
        if (tiling_->useFirstMoment != 0U) {
            asc_vf_call<ComputeVf<T, true>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, rowPartialAddr,
                                            static_cast<uint32_t>(count), RepeatTimes(count), inverseClip_, beta1_,
                                            oneMinusBeta1_, epsilon_);
        } else {
            asc_vf_call<ComputeVf<T, false>>(uAddr, momentAddr, momentOutAddr, accumulatorAddr, rowPartialAddr,
                                             static_cast<uint32_t>(count), RepeatTimes(count), inverseClip_, beta1_,
                                             oneMinusBeta1_, epsilon_);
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
            for (int64_t row = rowStart_; row < rowEnd; ++row) {
                ComputeOneRow(row, col, count);
            }
            CopyAccumulatorOut(col, count);
        }
    }

    __aicore__ inline void LoadAndMergePartial(int64_t producer, int64_t axisOffset, int64_t count)
    {
        LocalTensor<float> input = mergeInputQueue_.template AllocTensor<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(input, workspaceGm_[producer * tiling_->partialStride + axisOffset], params,
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        mergeInputQueue_.EnQue(input);
        input = mergeInputQueue_.template DeQue<float>();
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        LocalTensor<float> compensation = compensationBuf_.Get<float>();
        asc_vf_call<KahanAddFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(compensation.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(input.GetPhyAddr()),
                                    static_cast<uint32_t>(count), RepeatTimes(count));
        mergeInputQueue_.FreeTensor(input);
    }

    __aicore__ inline float ReduceAccumulator(int64_t count)
    {
        LocalTensor<float> accumulator = accumulatorBuf_.Get<float>();
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        asc_vf_call<ReduceFp32Vf>(reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(scalar.GetPhyAddr()),
                                  static_cast<uint32_t>(count), RepeatTimes(count));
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
        float coreCompensation = 0.0f;
        const int64_t mergeEnd = mergeStart_ + mergeCount_;
        for (int64_t axisOffset = mergeStart_; axisOffset < mergeEnd; axisOffset += tiling_->ubFactor) {
            const int64_t count = MinCount(mergeEnd, axisOffset, tiling_->ubFactor);
            ZeroAccumulator(count);
            ZeroCompensation(count);
            for (int64_t producer = 0; producer < tiling_->usedCoreNum; ++producer) {
                LoadAndMergePartial(producer, axisOffset, count);
            }
            const float corrected = ReduceAccumulator(count) - coreCompensation;
            const float nextTotal = coreTotal + corrected;
            coreCompensation = (nextTotal - coreTotal) - corrected;
            if (coreCompensation != coreCompensation) {
                coreCompensation = 0.0f;
            }
            coreTotal = nextTotal;
            CopyMergedOutput(axisOffset, count);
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
        LocalTensor<float> partials = finalPartialBuf_.Get<float>();
        const int64_t elements = tiling_->usedCoreNum * APPLY_CAME_PART3_WS_SLOT_ELEMENTS;
        DataCopyExtParams params{1, static_cast<uint32_t>(elements * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(partials, workspaceGm_[tiling_->globalPartialOffset], params,
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SyncPipe<HardEvent::MTE2_S>();
        float total = 0.0f;
        float compensation = 0.0f;
        for (int64_t core = 0; core < tiling_->usedCoreNum; ++core) {
            const float corrected = partials.GetValue(core * APPLY_CAME_PART3_WS_SLOT_ELEMENTS) - compensation;
            const float nextTotal = total + corrected;
            compensation = (nextTotal - total) - corrected;
            if (compensation != compensation) {
                compensation = 0.0f;
            }
            total = nextTotal;
        }
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        scalar.SetValue(0, total);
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
    TBuf<QuePosition::VECCALC> compensationBuf_;
    TBuf<QuePosition::VECCALC> scalarBuf_;
    TBuf<QuePosition::VECCALC> finalPartialBuf_;
};

} // namespace NsApplyCamePart3

#endif // OPS_NN_APPLY_CAME_PART3_H_
