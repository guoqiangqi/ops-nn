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
 * \file fake_quant_with_min_max_vars_per_channel_gradient_regbase.h
 * \brief regbase / MicroAPI implementation for FakeQuantWithMinMaxVarsPerChannelGradient (FP32).
 */

#ifndef FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_GRADIENT_REGBASE_H
#define FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_GRADIENT_REGBASE_H

#include "kernel_operator.h"

namespace FakeQuantWMMVPCG {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t FP32_VL = 64; // 256B / 4B per FP32 vector reg

static constexpr MicroAPI::CastTrait castTraitFp32ToInt32 = {
    MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitInt32ToFp32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
class Kernel {
public:
    __aicore__ inline Kernel() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR x, GM_ADDR minIn, GM_ADDR maxIn,
                                GM_ADDR bpx, GM_ADDR bpMin, GM_ADDR bpMax, GM_ADDR workspace,
                                const FakeQuantWithMinMaxVarsPerChannelGradientTilingData& tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void PrepareNudged();
    __aicore__ inline void ProcessOneRow(uint32_t absRowIdx, bool writeBpx, bool accumulate);
    __aicore__ inline void ComputeChunkRegbase(__ubuf__ T* gPtr, __ubuf__ T* xPtr,
                                               __ubuf__ T* loPtr, __ubuf__ T* hiPtr,
                                               __ubuf__ T* bpxPtr, __ubuf__ T* bpMinAccPtr,
                                               __ubuf__ T* bpMaxAccPtr, uint32_t calCount,
                                               bool accumulate);
    __aicore__ inline void EpilogueAtomicAdd();

    TPipe pipe_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> gradFullGm_;
    GlobalTensor<T> xFullGm_;
    GlobalTensor<T> minGm_;
    GlobalTensor<T> maxGm_;
    GlobalTensor<T> bpxGm_;
    GlobalTensor<T> bpMinGm_;
    GlobalTensor<T> bpMaxGm_;

    TBuf<TPosition::VECCALC> nudgedMinBuf_;
    TBuf<TPosition::VECCALC> nudgedMaxBuf_;
    TBuf<TPosition::VECCALC> bpMinAccBuf_;
    TBuf<TPosition::VECCALC> bpMaxAccBuf_;
    TBuf<TPosition::VECCALC> gBuf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> bpxBuf_;

    uint32_t blockIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t rowsThisCore_ = 0;
    uint32_t rowOffset_ = 0;
    uint32_t totalRows_ = 0;
    uint32_t channelNum_ = 0;
    uint32_t tileLen_ = 0;
    int32_t quantMinI_ = 0;
    int32_t quantMaxI_ = 0;
    uint32_t alignedDBytes_ = 0; // ceil(D, VL) * 4 bytes
};

template <typename T>
__aicore__ inline void Kernel<T>::Init(GM_ADDR gradients, GM_ADDR x, GM_ADDR minIn, GM_ADDR maxIn,
                                       GM_ADDR bpx, GM_ADDR bpMin, GM_ADDR bpMax, GM_ADDR workspace,
                                       const FakeQuantWithMinMaxVarsPerChannelGradientTilingData& tilingData)
{
    blockIdx_ = GetBlockIdx();
    usedCoreNum_ = tilingData.usedCoreNum;
    channelNum_ = tilingData.channelNum;
    totalRows_ = tilingData.totalRows;
    tileLen_ = tilingData.tileLen;
    quantMinI_ = tilingData.quantMin;
    quantMaxI_ = tilingData.quantMax;

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    uint32_t rowsPerCore = tilingData.rowsPerCore;
    uint32_t tailRows = tilingData.tailRows;
    if (blockIdx_ < tailRows) {
        rowsThisCore_ = rowsPerCore + 1;
        rowOffset_ = blockIdx_ * (rowsPerCore + 1);
    } else {
        rowsThisCore_ = rowsPerCore;
        rowOffset_ = tailRows * (rowsPerCore + 1) + (blockIdx_ - tailRows) * rowsPerCore;
    }

    uint64_t gmRowOffset = static_cast<uint64_t>(rowOffset_) * channelNum_;
    // NOTE: gradFullGm_/xFullGm_/bpxGm_ are addressed with absolute row indices in
    // ProcessOneRow (gmOffset = absRowIdx * channelNum_), so we MUST NOT pre-offset
    // them by gmRowOffset here — doing so would cause a double-offset write
    // (e.g., core 1 writing into row 2, cores beyond writing OOB).
    gradGm_.SetGlobalBuffer((__gm__ T*)gradients + gmRowOffset);
    xGm_.SetGlobalBuffer((__gm__ T*)x + gmRowOffset);
    bpxGm_.SetGlobalBuffer((__gm__ T*)bpx);
    gradFullGm_.SetGlobalBuffer((__gm__ T*)gradients);
    xFullGm_.SetGlobalBuffer((__gm__ T*)x);
    minGm_.SetGlobalBuffer((__gm__ T*)minIn);
    maxGm_.SetGlobalBuffer((__gm__ T*)maxIn);
    bpMinGm_.SetGlobalBuffer((__gm__ T*)bpMin);
    bpMaxGm_.SetGlobalBuffer((__gm__ T*)bpMax);

    // Allocate UB. Round D up to VL multiple to give vector loops headroom.
    uint32_t alignedD = ((channelNum_ + FP32_VL - 1) / FP32_VL) * FP32_VL;
    alignedDBytes_ = alignedD * sizeof(T);
    pipe_.InitBuffer(nudgedMinBuf_, alignedDBytes_);
    pipe_.InitBuffer(nudgedMaxBuf_, alignedDBytes_);
    pipe_.InitBuffer(bpMinAccBuf_, alignedDBytes_);
    pipe_.InitBuffer(bpMaxAccBuf_, alignedDBytes_);

    uint32_t tileBytes = tileLen_ * sizeof(T);
    pipe_.InitBuffer(gBuf_, tileBytes);
    pipe_.InitBuffer(xBuf_, tileBytes);
    pipe_.InitBuffer(bpxBuf_, tileBytes);
}

template <typename T>
__aicore__ inline void Kernel<T>::PrepareNudged()
{
    LocalTensor<T> minLocal = nudgedMinBuf_.template Get<T>();
    LocalTensor<T> maxLocal = nudgedMaxBuf_.template Get<T>();
    LocalTensor<T> bpMinAccLocal = bpMinAccBuf_.template Get<T>();
    LocalTensor<T> bpMaxAccLocal = bpMaxAccBuf_.template Get<T>();

    // 1) DataCopyPad min/max into UB.
    DataCopyExtParams cp{1, static_cast<uint32_t>(channelNum_ * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(minLocal, minGm_, cp, pad);
    DataCopyPad(maxLocal, maxGm_, cp, pad);

    PipeBarrier<PIPE_ALL>();

    // 2) Compute nudged_min / nudged_max in-place using MicroAPI.
    const float qRange = static_cast<float>(quantMaxI_ - quantMinI_);
    const float invQRange = (qRange != 0.0f) ? (1.0f / qRange) : 0.0f;
    const float qminF = static_cast<float>(quantMinI_);
    const float qmaxF = static_cast<float>(quantMaxI_);

#ifdef __CCE_AICORE__
    uint16_t loopNum = static_cast<uint16_t>((channelNum_ + FP32_VL - 1) / FP32_VL);
    __ubuf__ T* minPtr = (__ubuf__ T*)minLocal.GetPhyAddr();
    __ubuf__ T* maxPtr = (__ubuf__ T*)maxLocal.GetPhyAddr();
    __ubuf__ T* accMinPtr = (__ubuf__ T*)bpMinAccLocal.GetPhyAddr();
    __ubuf__ T* accMaxPtr = (__ubuf__ T*)bpMaxAccLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vMin;
        AscendC::MicroAPI::RegTensor<float> vMax;
        AscendC::MicroAPI::RegTensor<float> vScale;
        AscendC::MicroAPI::RegTensor<float> vZpf;
        AscendC::MicroAPI::RegTensor<float> vNzpRound;
        AscendC::MicroAPI::RegTensor<int32_t> vNzpInt;
        AscendC::MicroAPI::RegTensor<float> vNzp;
        AscendC::MicroAPI::RegTensor<float> vNudgedMin;
        AscendC::MicroAPI::RegTensor<float> vNudgedMax;
        AscendC::MicroAPI::RegTensor<float> vQminVec;
        AscendC::MicroAPI::RegTensor<float> vQmaxVec;
        AscendC::MicroAPI::RegTensor<float> vZero;
        AscendC::MicroAPI::RegTensor<float> vNegInf;
        AscendC::MicroAPI::RegTensor<float> vPosInf;
        AscendC::MicroAPI::MaskReg pMask;
        AscendC::MicroAPI::MaskReg cmpLo;
        AscendC::MicroAPI::MaskReg cmpHi;
        AscendC::MicroAPI::MaskReg cmpDegenerate;

        AscendC::MicroAPI::Duplicate(vQminVec, qminF);
        AscendC::MicroAPI::Duplicate(vQmaxVec, qmaxF);
        AscendC::MicroAPI::Duplicate(vZero, 0.0f);
        // Use large finite sentinels (FP32 ±3.4e38) to mark degenerate (max==min) channels.
        AscendC::MicroAPI::Duplicate(vNegInf, -3.4e38f);
        AscendC::MicroAPI::Duplicate(vPosInf, 3.4e38f);

        uint32_t remain = channelNum_;
        for (uint16_t i = 0; i < loopNum; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(remain);
            AscendC::MicroAPI::DataCopy(vMin, minPtr + i * FP32_VL);
            AscendC::MicroAPI::DataCopy(vMax, maxPtr + i * FP32_VL);

            // scale = (max - min) * invQRange
            AscendC::MicroAPI::Sub(vScale, vMax, vMin, pMask);
            // Detect degenerate case (max <= min  =>  scale <= 0). TF passes gradient through:
            // bp_x = g, bp_min = bp_max = 0. We achieve this by forcing nudged_min = -inf,
            // nudged_max = +inf so x < nudged_min and x > nudged_max are always false.
            AscendC::MicroAPI::Compare<float, CMPMODE::LE>(cmpDegenerate, vScale, vZero, pMask);
            AscendC::MicroAPI::Muls(vScale, vScale, invQRange, pMask);

            // zpf = quantMin - min / scale
            AscendC::MicroAPI::Div(vZpf, vMin, vScale, pMask);
            AscendC::MicroAPI::Sub(vZpf, vQminVec, vZpf, pMask);

            // round(zpf) via fp32->int32(CAST_RINT)->fp32.
            AscendC::MicroAPI::Cast<int32_t, float, castTraitFp32ToInt32>(vNzpInt, vZpf, pMask);
            AscendC::MicroAPI::Cast<float, int32_t, castTraitInt32ToFp32>(vNzpRound, vNzpInt, pMask);

            // Clamp based on the *unrounded* zpf vs (qmin, qmax) — matches TF.
            AscendC::MicroAPI::Compare<float, CMPMODE::LT>(cmpLo, vZpf, vQminVec, pMask);
            AscendC::MicroAPI::Compare<float, CMPMODE::GT>(cmpHi, vZpf, vQmaxVec, pMask);

            AscendC::MicroAPI::Select(vNzp, vQminVec, vNzpRound, cmpLo);
            AscendC::MicroAPI::Select(vNzp, vQmaxVec, vNzp, cmpHi);

            // nudged_min = (qmin - nzp) * scale
            AscendC::MicroAPI::Sub(vNudgedMin, vQminVec, vNzp, pMask);
            AscendC::MicroAPI::Mul(vNudgedMin, vNudgedMin, vScale, pMask);
            // nudged_max = (qmax - nzp) * scale
            AscendC::MicroAPI::Sub(vNudgedMax, vQmaxVec, vNzp, pMask);
            AscendC::MicroAPI::Mul(vNudgedMax, vNudgedMax, vScale, pMask);

            // Degenerate (max <= min): force nudged_min = -inf, nudged_max = +inf so that
            // (x < nudged_min) and (x > nudged_max) are always false; bp_x = g, bp_min/max = 0.
            AscendC::MicroAPI::Select(vNudgedMin, vNegInf, vNudgedMin, cmpDegenerate);
            AscendC::MicroAPI::Select(vNudgedMax, vPosInf, vNudgedMax, cmpDegenerate);

            AscendC::MicroAPI::DataCopy(minPtr + i * FP32_VL, vNudgedMin, pMask);
            AscendC::MicroAPI::DataCopy(maxPtr + i * FP32_VL, vNudgedMax, pMask);

            // zero accumulators
            AscendC::MicroAPI::DataCopy(accMinPtr + i * FP32_VL, vZero, pMask);
            AscendC::MicroAPI::DataCopy(accMaxPtr + i * FP32_VL, vZero, pMask);

            if (remain >= FP32_VL) {
                remain -= FP32_VL;
            } else {
                remain = 0;
            }
        }
    }
#endif
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Kernel<T>::ComputeChunkRegbase(__ubuf__ T* gPtr, __ubuf__ T* xPtr,
                                                     __ubuf__ T* loPtr, __ubuf__ T* hiPtr,
                                                     __ubuf__ T* bpxPtr, __ubuf__ T* bpMinAccPtr,
                                                     __ubuf__ T* bpMaxAccPtr, uint32_t calCount,
                                                     bool accumulate)
{
#ifdef __CCE_AICORE__
    uint16_t loopNum = static_cast<uint16_t>((calCount + FP32_VL - 1) / FP32_VL);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vG;
        AscendC::MicroAPI::RegTensor<float> vX;
        AscendC::MicroAPI::RegTensor<float> vLo;
        AscendC::MicroAPI::RegTensor<float> vHi;
        AscendC::MicroAPI::RegTensor<float> vBpx;
        AscendC::MicroAPI::RegTensor<float> vBpMinAcc;
        AscendC::MicroAPI::RegTensor<float> vBpMaxAcc;
        AscendC::MicroAPI::RegTensor<float> vAddMin;
        AscendC::MicroAPI::RegTensor<float> vAddMax;
        AscendC::MicroAPI::RegTensor<float> vZero;
        AscendC::MicroAPI::MaskReg pMask;
        AscendC::MicroAPI::MaskReg cmpLo;
        AscendC::MicroAPI::MaskReg cmpHi;

        AscendC::MicroAPI::Duplicate(vZero, 0.0f);

        uint32_t remain = calCount;
        for (uint16_t i = 0; i < loopNum; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(remain);

            AscendC::MicroAPI::DataCopy(vG, gPtr + i * FP32_VL);
            AscendC::MicroAPI::DataCopy(vX, xPtr + i * FP32_VL);
            AscendC::MicroAPI::DataCopy(vLo, loPtr + i * FP32_VL);
            AscendC::MicroAPI::DataCopy(vHi, hiPtr + i * FP32_VL);
            if (accumulate) {
                AscendC::MicroAPI::DataCopy(vBpMinAcc, bpMinAccPtr + i * FP32_VL);
                AscendC::MicroAPI::DataCopy(vBpMaxAcc, bpMaxAccPtr + i * FP32_VL);
            }

            AscendC::MicroAPI::Compare<float, CMPMODE::LT>(cmpLo, vX, vLo, pMask);
            AscendC::MicroAPI::Compare<float, CMPMODE::GT>(cmpHi, vX, vHi, pMask);

            // Build mask_in_range as a 0/1 float vector, then bpx = g * mask. This matches TF's
            // bit-exact behavior: when g is negative and out of range, bpx = -0.0 (sign preserved
            // through multiplication by +0.0), instead of +0.0 from a plain Select.
            AscendC::MicroAPI::RegTensor<float> vOne;
            AscendC::MicroAPI::RegTensor<float> vMask;
            AscendC::MicroAPI::Duplicate(vOne, 1.0f);
            AscendC::MicroAPI::Select(vMask, vZero, vOne, cmpLo);  // 0 if x<lo else 1
            AscendC::MicroAPI::Select(vMask, vZero, vMask, cmpHi); // 0 if x>hi else keep
            AscendC::MicroAPI::Mul(vBpx, vG, vMask, pMask);
            AscendC::MicroAPI::DataCopy(bpxPtr + i * FP32_VL, vBpx, pMask);

            if (accumulate) {
                // bp_min_acc += where(x<lo, g, 0)
                AscendC::MicroAPI::Select(vMask, vOne, vZero, cmpLo);
                AscendC::MicroAPI::Mul(vAddMin, vG, vMask, pMask);
                AscendC::MicroAPI::Add(vBpMinAcc, vBpMinAcc, vAddMin, pMask);
                AscendC::MicroAPI::DataCopy(bpMinAccPtr + i * FP32_VL, vBpMinAcc, pMask);

                // bp_max_acc += where(x>hi, g, 0)
                AscendC::MicroAPI::Select(vMask, vOne, vZero, cmpHi);
                AscendC::MicroAPI::Mul(vAddMax, vG, vMask, pMask);
                AscendC::MicroAPI::Add(vBpMaxAcc, vBpMaxAcc, vAddMax, pMask);
                AscendC::MicroAPI::DataCopy(bpMaxAccPtr + i * FP32_VL, vBpMaxAcc, pMask);
            }

            if (remain >= FP32_VL) {
                remain -= FP32_VL;
            } else {
                remain = 0;
            }
        }
    }
#endif
}

template <typename T>
__aicore__ inline void Kernel<T>::ProcessOneRow(uint32_t absRowIdx, bool writeBpx, bool accumulate)
{
    LocalTensor<T> nudgedMinLocal = nudgedMinBuf_.template Get<T>();
    LocalTensor<T> nudgedMaxLocal = nudgedMaxBuf_.template Get<T>();
    LocalTensor<T> bpMinAccLocal = bpMinAccBuf_.template Get<T>();
    LocalTensor<T> bpMaxAccLocal = bpMaxAccBuf_.template Get<T>();
    LocalTensor<T> gLocal = gBuf_.template Get<T>();
    LocalTensor<T> xLocal = xBuf_.template Get<T>();
    LocalTensor<T> bpxLocal = bpxBuf_.template Get<T>();

    __ubuf__ T* loPtr = (__ubuf__ T*)nudgedMinLocal.GetPhyAddr();
    __ubuf__ T* hiPtr = (__ubuf__ T*)nudgedMaxLocal.GetPhyAddr();
    __ubuf__ T* bpMinAccPtr = (__ubuf__ T*)bpMinAccLocal.GetPhyAddr();
    __ubuf__ T* bpMaxAccPtr = (__ubuf__ T*)bpMaxAccLocal.GetPhyAddr();

    uint32_t numChunks = (channelNum_ + tileLen_ - 1) / tileLen_;
    for (uint32_t c = 0; c < numChunks; ++c) {
        uint32_t offset = c * tileLen_;
        uint32_t calCount = (channelNum_ - offset >= tileLen_) ? tileLen_ : (channelNum_ - offset);
        uint64_t gmOffset = static_cast<uint64_t>(absRowIdx) * channelNum_ + offset;

        DataCopyExtParams cp{1, static_cast<uint32_t>(calCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(gLocal, gradFullGm_[gmOffset], cp, pad);
        DataCopyPad(xLocal, xFullGm_[gmOffset], cp, pad);
        PipeBarrier<PIPE_ALL>();

        __ubuf__ T* gPtr = (__ubuf__ T*)gLocal.GetPhyAddr();
        __ubuf__ T* xPtr = (__ubuf__ T*)xLocal.GetPhyAddr();
        __ubuf__ T* bpxPtr = (__ubuf__ T*)bpxLocal.GetPhyAddr();

        ComputeChunkRegbase(gPtr, xPtr, loPtr + offset, hiPtr + offset, bpxPtr,
                            bpMinAccPtr + offset, bpMaxAccPtr + offset, calCount, accumulate);

        PipeBarrier<PIPE_ALL>();
        if (writeBpx) {
            DataCopyPad(bpxGm_[gmOffset], bpxLocal, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename T>
__aicore__ inline void Kernel<T>::EpilogueAtomicAdd()
{
    LocalTensor<T> bpMinAccLocal = bpMinAccBuf_.template Get<T>();
    LocalTensor<T> bpMaxAccLocal = bpMaxAccBuf_.template Get<T>();

    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams cp{1, static_cast<uint32_t>(channelNum_ * sizeof(T)), 0, 0, 0};
    DataCopyPad(bpMinGm_, bpMinAccLocal, cp);
    DataCopyPad(bpMaxGm_, bpMaxAccLocal, cp);
}

template <typename T>
__aicore__ inline void Kernel<T>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    PrepareNudged();

    // Phase 1: All cores compute bp_x for their assigned rows in parallel.
    // accumulate=false so bp_min/bp_max accumulators are untouched here.
    for (uint32_t r = 0; r < rowsThisCore_; ++r) {
        ProcessOneRow(rowOffset_ + r, /*writeBpx=*/true, /*accumulate=*/false);
    }

    SyncAll();

    // Phase 2: Single-core deterministic reduction for bp_min/bp_max in row-major
    // order, exactly matching TF's reduction order (bit-exact).
    if (blockIdx_ == 0) {
        for (uint32_t r = 0; r < totalRows_; ++r) {
            ProcessOneRow(r, /*writeBpx=*/false, /*accumulate=*/true);
        }
        EpilogueAtomicAdd();
    }
}

} // namespace FakeQuantWMMVPCG

#endif // FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_GRADIENT_REGBASE_H
