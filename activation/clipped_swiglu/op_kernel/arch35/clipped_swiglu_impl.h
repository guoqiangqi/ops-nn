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
 * \file clipped_swiglu_impl.h
 * \brief ClippedSwiglu kernel implementation for arch35 (910d / Ascend950, regbase)
 *
 * Template parameters: <typename inType, uint64_t isGroup, uint64_t isInterleaved>
 *
 * Pipeline (groupIndex exists):
 *   ReduceAllVf -> CalTiling -> CopyIn -> ComputeSwiglu -> CopyUb2Ub -> CopyOut
 *
 * Pipeline (no groupIndex):
 *   CalTiling -> CopyIn -> ComputeSwiglu -> CopyUb2Ub -> CopyOut
 */

#ifndef _CLIPPED_SWIGLU_IMPL_H_
#define _CLIPPED_SWIGLU_IMPL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clipped_swiglu_tiling_data.h"
#include "clipped_swiglu_tiling_key.h"

namespace ClippedSwigluOps {
using namespace AscendC;

constexpr int64_t DB_BUFFER = 2;
constexpr int64_t SWI_FACTOR = 2;
constexpr int64_t REDUCE_SUM_BUF_SIZE = 32; // bytes for reduceSum buffer (groupIndex)

// Cast traits for 910d MicroAPI
static constexpr AscendC::MicroAPI::CastTrait CAST_X_TO_FP32_ZERO = { AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN };
static constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_FP16_BF16 = { AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT };
static constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_FP16_NONE = { AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE };

// ============================================================================
// ClippedSwigluRegbase — main kernel class
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
class ClippedSwigluRegbase {
public:
    __aicore__ inline ClippedSwigluRegbase(const ClippedSwigluTilingData *tiling, TPipe *pipe)
        : tl_(tiling), pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ReduceAllVf(int64_t &allB);
    __aicore__ inline void CalTilingParam(int64_t allB);
    __aicore__ inline void CopyIn(int64_t bBlockOffset, int64_t curBatches,
        int64_t hBlockOffset, int64_t curPairs);
    __aicore__ inline void ComputeSwiglu(int64_t curPairs);
    __aicore__ inline void CopyUb2Ub(int64_t curPairs);
    __aicore__ inline void CopyOut(int64_t bBlockOffset, int64_t curBatches,
        int64_t hBlockOffset, int64_t curPairs);

    // Tiling data (device-side)
    const ClippedSwigluTilingData *tl_;

    // Pipe
    TPipe *pipe_;

    // Global memory tensors
    GlobalTensor<inType> xGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<inType> yGm_;

    // UB buffers
    TQue<QuePosition::VECIN, DB_BUFFER> inXQue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outYQue_;
    TBuf<TPosition::VECCALC> vectorBuf_;
    TBuf<TPosition::VECCALC> reduceSumBuf_;

    // Block-level bookkeeping
    uint32_t blockIdx_ = GetBlockIdx();
    int64_t usedCoreNum_ = 0;
    int64_t hUbFactor_ = 0;
    int64_t bUbFactor_ = 0;
    // Derived loop parameters (set by CalTilingParam)
    int64_t batchPreBlock_ = 0;
    int64_t bBlockOffset_ = 0;
    int64_t hBlockOffset_ = 0;
    int64_t bLoopTimes_ = 0;
    int64_t hLoopTimes_ = 0;
    int64_t pairFrontLoop_ = 0;
    int64_t pairLastLoop_ = 0;
};

// ============================================================================
// Init — set up GlobalTensors and allocate UB buffers
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::Init(
    GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ inType *)x);
    yGm_.SetGlobalBuffer((__gm__ inType *)y);
    if constexpr (isGroup == 1) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t *)groupIndex);
    }

    hUbFactor_ = tl_->hUbFactor;
    bUbFactor_ = tl_->bUbFactor;

    // Buffer sizes
    int64_t halfSize = hUbFactor_ * bUbFactor_;
    int64_t inXSize = halfSize * SWI_FACTOR * static_cast<int64_t>(sizeof(inType)); // A+B
    int64_t outYSize = halfSize * static_cast<int64_t>(sizeof(inType));
    int64_t vecBufSize = halfSize * static_cast<int64_t>(sizeof(inType));
    int64_t rsBufSize = (isGroup == 1) ? REDUCE_SUM_BUF_SIZE : 0;

    // Align all buffer sizes to 32 bytes
    inXSize = (inXSize + 32 - 1) / 32 * 32;
    outYSize = (outYSize + 32 - 1) / 32 * 32;
    vecBufSize = (vecBufSize + 32 - 1) / 32 * 32;

    pipe_->InitBuffer(inXQue_, DB_BUFFER, inXSize);
    pipe_->InitBuffer(outYQue_, DB_BUFFER, outYSize);
    pipe_->InitBuffer(vectorBuf_, vecBufSize);
    if (rsBufSize > 0) {
        pipe_->InitBuffer(reduceSumBuf_, rsBufSize);
    }
}

// ============================================================================
// ReduceAllVf — sum groupIndex elements to get total batch count (allB)
// Reuses inXQue_ for groupIndex data, no separate groupQueue.
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::ReduceAllVf(int64_t &allB)
{
    int64_t groupNum = tl_->groupNum;

    // Copy groupIndex from GM to UB (reuse inXQue)
    LocalTensor<int64_t> groupLocal = inXQue_.AllocTensor<int64_t>();
    DataCopyPad(groupLocal, groupIndexGm_[0],
        {.blockCount = 1, .blockLen = static_cast<uint32_t>(groupNum * sizeof(int64_t)),
         .srcStride = 0, .dstStride = 0});
    inXQue_.EnQue(groupLocal);
    groupLocal = inXQue_.DeQue<int64_t>();

    LocalTensor<int64_t> reduceSumUb = reduceSumBuf_.Get<int64_t>();

    // ReduceAllVf using MicroAPI
    uint32_t vfTidx = AscendC::platform::GetVRegSize() / sizeof(int64_t);
    uint16_t times = groupNum / vfTidx;
    uint32_t tailNum = groupNum % vfTidx;
    uint16_t tailTimes = (tailNum != 0) ? 1 : 0;

    auto dstAddr = (__ubuf__ int64_t *)reduceSumUb.GetPhyAddr();
    auto srcAddr = (__ubuf__ int64_t *)groupLocal.GetPhyAddr();
    auto srcAddr1 = (__ubuf__ int64_t *)groupLocal[times * vfTidx].GetPhyAddr();

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<int64_t> addReg;
        AscendC::MicroAPI::RegTensor<int64_t> reduceSumReg;
        AscendC::MicroAPI::RegTensor<int64_t> reduceSumTReg;
        AscendC::MicroAPI::RegTensor<int64_t> srcReg;
        AscendC::MicroAPI::Duplicate(addReg, 0);
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<int64_t, AscendC::MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < times; i++) {
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<int64_t>(i, vfTidx);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr, srcIdxOffset);
            AscendC::MicroAPI::Add(addReg, addReg, srcReg, mask);
        }
        AscendC::MicroAPI::ReduceSum(reduceSumReg, addReg, mask);
        for (uint16_t j = 0; j < tailTimes; j++) {
            AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<int64_t>(tailNum);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr1);
            AscendC::MicroAPI::ReduceSum(reduceSumTReg, srcReg, maskT);
            AscendC::MicroAPI::Add(reduceSumReg, reduceSumTReg, reduceSumReg, maskT);
        }
        AscendC::MicroAPI::MaskReg maskOne = AscendC::MicroAPI::CreateMask<int64_t, AscendC::MicroAPI::MaskPattern::VL1>();
        AscendC::MicroAPI::DataCopy(dstAddr, reduceSumReg, maskOne);
    }

    // Sync V->S after MicroAPI block
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);

    // Free groupIndex tensor (re-initializes inXQue state)
    inXQue_.FreeTensor(groupLocal);

    // Compute allB (total batches) from the ReduceSum result
    int64_t groupSum = static_cast<int64_t>(reduceSumUb.GetValue(0));
    allB = (groupSum < tl_->dimBatchSize) ? groupSum : tl_->dimBatchSize;
}

// ============================================================================
// CalTilingParam — derive kernel-side tiling from allB and tiling data
//
// Core split strategy:
//   (1) isInterleaved==0: 2D split bCore*hCore. bCore=min(allB,realCoreNum), hCore=realCoreNum/bCore.
//       usedCoreNum_ = bCore * hCore. Outer b-loop, inner h-loop.
//   (2) isInterleaved==1: bCore=1, hCore=realCoreNum. All cores for H. b-loop runs 1 time.
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::CalTilingParam(int64_t allB)
{
    if constexpr (isInterleaved == 0) {
        // 2D core split: prioritize batch-level parallelism
        int64_t coreNum = tl_->realCoreNum;
        int64_t bCore = (allB < coreNum) ? allB : coreNum;
        int64_t hCore = coreNum / bCore;
        usedCoreNum_ = bCore * hCore;

        int64_t bIdx = blockIdx_ / hCore;
        int64_t hIdx = blockIdx_ % hCore;

        // Batch-level split
        int64_t batchFrontBlock = (allB + bCore - 1) / bCore;
        int64_t batchLastBlock = allB - batchFrontBlock * (bCore - 1);
        batchPreBlock_ = (bIdx < (bCore - 1)) ? batchFrontBlock : batchLastBlock;
        bBlockOffset_ = bIdx * batchFrontBlock;

        // H-level split
        int64_t hFrontBlock = (tl_->dimH + hCore - 1) / hCore;
        int64_t hLastBlock = tl_->dimH - hFrontBlock * (hCore - 1);
        int64_t hPreBlock = (hIdx < (hCore - 1)) ? hFrontBlock : hLastBlock;
        hBlockOffset_ = hIdx * hFrontBlock;

        bLoopTimes_ = (batchPreBlock_ + tl_->bUbFactor - 1) / tl_->bUbFactor;
        hLoopTimes_ = (hPreBlock + tl_->hUbFactor - 1) / tl_->hUbFactor;
        pairLastLoop_ = hPreBlock - tl_->hUbFactor * (hLoopTimes_ - 1);
        pairFrontLoop_ = tl_->hUbFactor;

    } else {
        // bCore=1, all cores for H. b-loop runs 1 time.
        int64_t coreNum = tl_->realCoreNum;
        usedCoreNum_ = coreNum;

        batchPreBlock_ = allB;
        bBlockOffset_ = 0;

        // 1D pair split across hCore
        int64_t pairTotal = allB * tl_->dimH;
        int64_t pairFrontBlock = (pairTotal + coreNum - 1) / coreNum;
        int64_t pairLastBlock = pairTotal - pairFrontBlock * (coreNum - 1);
        int64_t pairPreBlock = (blockIdx_ < (coreNum - 1)) ? pairFrontBlock : pairLastBlock;
        hBlockOffset_ = blockIdx_ * pairFrontBlock;

        bLoopTimes_ = 1;
        hLoopTimes_ = (pairPreBlock + tl_->hUbFactor - 1) / tl_->hUbFactor;
        pairLastLoop_ = pairPreBlock - tl_->hUbFactor * (hLoopTimes_ - 1);
        pairFrontLoop_ = tl_->hUbFactor;
    }
}

// ============================================================================
// Process — main kernel pipeline
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::Process()
{
    // Step 1: ReduceAllVf (only when groupIndex exists)
    int64_t allB;
    if constexpr (isGroup == 1) {
        ReduceAllVf(allB);
    } else {
        allB = tl_->dimBatchSize;
    }

    // Step 2: CalTilingParam
    CalTilingParam(allB);

    // Skip if this core is not used
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    // Step 3: Process loops
    for (int64_t bi = 0; bi < bLoopTimes_; bi++) {
        int64_t bOffset = bBlockOffset_ + bi * tl_->bUbFactor;
        int64_t curBatches = (bi == bLoopTimes_ - 1) ? (batchPreBlock_ - bi * tl_->bUbFactor) : tl_->bUbFactor;
        for (int64_t hi = 0; hi < hLoopTimes_; hi++) {
            int64_t hOffset = hBlockOffset_ + hi * tl_->hUbFactor;
            int64_t curPairs = (hi == hLoopTimes_ - 1) ? pairLastLoop_ : pairFrontLoop_;
            CopyIn(bOffset, curBatches, hOffset, curPairs);
            ComputeSwiglu(curPairs);
            CopyUb2Ub(curPairs);
            CopyOut(bOffset, curBatches, hOffset, curPairs);
        }
    }
}

// ============================================================================
// CopyIn — data copy from GM to UB (inXQue)
//
// interleaved=False: Two DataCopyPad calls for left (A) and right (B) halves
// interleaved=True:  One DataCopyPad call for interleaved A/B data
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::CopyIn(
    int64_t bBlockOffset, int64_t curBatches, int64_t hBlockOffset, int64_t curPairs)
{
    int64_t halfSize = hUbFactor_ * bUbFactor_;
    LocalTensor<inType> xLocal = inXQue_.AllocTensor<inType>();

    if constexpr (isInterleaved == 0) {
        // Non-interleaved: two DataCopyPad calls
        // Left half (A): from gm[bBlockOffset * dimH * 2 + hBlockOffset]
        // Right half (B): from gm[bBlockOffset * dimH * 2 + hBlockOffset + dimH]
        int64_t leftGmOffset = bBlockOffset * tl_->dimH * 2 + hBlockOffset;

        DataCopyPad(xLocal, xGm_[leftGmOffset],
            {.blockCount = static_cast<uint16_t>(curBatches),
             .blockLen = static_cast<uint32_t>(curPairs * sizeof(inType)),
             .srcStride = static_cast<uint32_t>((tl_->dimH * 2 - curPairs) * sizeof(inType)),
             .dstStride = 0});

        DataCopyPad(xLocal[halfSize], xGm_[leftGmOffset + tl_->dimH],
            {.blockCount = static_cast<uint16_t>(curBatches),
             .blockLen = static_cast<uint32_t>(curPairs * sizeof(inType)),
             .srcStride = static_cast<uint32_t>((tl_->dimH * 2 - curPairs) * sizeof(inType)),
             .dstStride = 0});

    } else {
        // Interleaved: one DataCopyPad call — contiguous 2*curPairs elements
        // GM layout for pair (batch, h): A at batch*2n+2h, B at batch*2n+2h+1
        int64_t inputGmOffset = (bBlockOffset * tl_->dimH + hBlockOffset) * SWI_FACTOR;

        DataCopyPad(xLocal, xGm_[inputGmOffset],
            {.blockCount = 1,
             .blockLen = static_cast<uint32_t>(curPairs * SWI_FACTOR * sizeof(inType)),
             .srcStride = 0,
             .dstStride = 0});
    }

    inXQue_.EnQue(xLocal);
}

// ============================================================================
// ComputeSwiglu — SwiGLU activation
//
// SwiGLU: y = clamp(A, max=limit) * sigmoid(alpha * clamp(A, max=limit)) * (clamp(B, -limit, limit) + bias)
//
// For interleaved=False:
//   xLocal: [A(0..halfSize-1)][B(halfSize..2*halfSize-1)]
//   Cast A and B to float, compute, cast back.
//   Result -> vectorBuf.
//
// For interleaved=True:
//   xLocal has interleaved A/B data.
//   Use MicroAPI DIST_DINTLV_B16 to separate even(A) and odd(B) elements.
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::ComputeSwiglu(int64_t curPairs)
{
    LocalTensor<inType> xLocal = inXQue_.DeQue<inType>();
    int64_t halfSize = hUbFactor_ * bUbFactor_;

    if constexpr (isInterleaved == 0) {
        // ---- Non-interleaved: use standard AscendC APIs ----
        LocalTensor<inType> vecLocal = vectorBuf_.Get<inType>();

        // Reinterpret for float computation
        LocalTensor<float> xFloatLocal = xLocal.template ReinterpretCast<float>();
        LocalTensor<float> aFloat = xFloatLocal; // A starts at offset 0
        LocalTensor<float> bFloat = xFloatLocal[halfSize]; // B starts at halfSize
        LocalTensor<float> tmpUb = vecLocal.template ReinterpretCast<float>();

        // Cast A and B to float
        if constexpr (!IsSameType<inType, float>::value) {
            Cast(aFloat, xLocal, AscendC::RoundMode::CAST_NONE, curPairs);
            PipeBarrier<PIPE_V>();
            Cast(bFloat, xLocal[halfSize], AscendC::RoundMode::CAST_NONE, curPairs);
            PipeBarrier<PIPE_V>();
        }

        // B: clamp to [-limit, limit] + bias
        Mins(bFloat, bFloat, tl_->gluLimit, curPairs);
        PipeBarrier<PIPE_V>();
        Maxs(bFloat, bFloat, -tl_->gluLimit, curPairs);
        PipeBarrier<PIPE_V>();
        Adds(bFloat, bFloat, tl_->gluBias, curPairs);
        PipeBarrier<PIPE_V>();

        // A: clamp to limit (upper bound only)
        Mins(aFloat, aFloat, tl_->gluLimit, curPairs);
        PipeBarrier<PIPE_V>();

        // sigmoid(alpha * A) * A = A / (1 + exp(-alpha * A))
        Muls(tmpUb, aFloat, -tl_->gluAlpha, curPairs);
        PipeBarrier<PIPE_V>();
        Exp(tmpUb, tmpUb, curPairs);
        PipeBarrier<PIPE_V>();
        Adds(tmpUb, tmpUb, 1.0f, curPairs);
        PipeBarrier<PIPE_V>();
        Div(tmpUb, aFloat, tmpUb, curPairs);
        PipeBarrier<PIPE_V>();

        // Final: y = sigmoid(alpha*A) * A * B
        LocalTensor<float> yFloat = vecLocal.template ReinterpretCast<float>();
        Mul(yFloat, tmpUb, bFloat, curPairs);
        PipeBarrier<PIPE_V>();

        // Cast back to inType (in-place in vectorBuf)
        if constexpr (!IsSameType<inType, float>::value) {
            LocalTensor<inType> yLocal = vecLocal.template ReinterpretCast<inType>();
            if constexpr (IsSameType<inType, half>::value) {
                Cast(yLocal, yFloat, AscendC::RoundMode::CAST_NONE, curPairs);
            } else {
                Cast(yLocal, yFloat, AscendC::RoundMode::CAST_RINT, curPairs);
            }
            PipeBarrier<PIPE_V>();
        }

        inXQue_.FreeTensor(xLocal);

    } else {
        // ---- Interleaved: use MicroAPI VF interleaved load ----
        auto aAddr = (__ubuf__ inType *)xLocal.GetPhyAddr();
        auto outAddr = (__ubuf__ inType *)vectorBuf_.Get<inType>().GetPhyAddr();
        uint32_t vfLenFp32 = AscendC::platform::GetVRegSize() / sizeof(float);

        // For interleaved data, DIST_DINTLV_B16 loads byteCount bytes and splits
        // into even (A) and odd (B). We need vfLenFp32 elements output,
        // so we load vfLenFp32 * 2 * sizeof(inType) bytes of source data.
        uint32_t byteCount = vfLenFp32 * SWI_FACTOR * sizeof(inType);
        uint16_t loopTimes = curPairs / vfLenFp32;
        uint32_t tailNum = curPairs % vfLenFp32;

        float gluLimit = tl_->gluLimit;
        float gluBias = tl_->gluBias;
        float gluAlpha = tl_->gluAlpha;
        float negLimit = -tl_->gluLimit;
        float negAlpha = -tl_->gluAlpha;
        float one = 1.0f;

        __VEC_SCOPE__ {
            AscendC::MicroAPI::RegTensor<inType> regA, regB;
            AscendC::MicroAPI::RegTensor<float> vregA, vregB;
            AscendC::MicroAPI::RegTensor<float> tmpReg, expReg, sigReg, outReg;
            AscendC::MicroAPI::RegTensor<float> limitReg, negLimitReg;
            AscendC::MicroAPI::RegTensor<inType> outTypeReg;

            AscendC::MicroAPI::Duplicate(limitReg, gluLimit);
            AscendC::MicroAPI::Duplicate(negLimitReg, negLimit);
            AscendC::MicroAPI::MaskReg maskAll = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::MaskReg maskIn = AscendC::MicroAPI::UpdateMask<inType>(vfLenFp32);

            // Full-chunk loop
            for (uint16_t i = 0; i < loopTimes; i++) {
                // Interleaved load: even -> regA, odd -> regB
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(regA, regB, aAddr, byteCount);

                // Cast to float
                AscendC::MicroAPI::Cast<float, inType, CAST_X_TO_FP32_ZERO>(vregA, regA, maskAll);
                AscendC::MicroAPI::Cast<float, inType, CAST_X_TO_FP32_ZERO>(vregB, regB, maskAll);

                // SwiGLU compute
                // Clamp A: min(A, limit)
                AscendC::MicroAPI::Min<float>(vregA, vregA, limitReg, maskAll);

                // Clamp B: min(B, limit), max(B, -limit), add bias
                AscendC::MicroAPI::Min<float>(vregB, vregB, limitReg, maskAll);
                AscendC::MicroAPI::Max<float>(vregB, vregB, negLimitReg, maskAll);
                AscendC::MicroAPI::Adds<float>(vregB, vregB, gluBias, maskAll);

                // sigmoid(alpha * A) = 1 / (1 + exp(-alpha * A))
                // SwiGLU: A * sigmoid(alpha * A) * B = A / (1 + exp(-alpha * A)) * B
                AscendC::MicroAPI::Muls<float>(tmpReg, vregA, negAlpha, maskAll);
                AscendC::MicroAPI::Exp(expReg, tmpReg, maskAll);
                AscendC::MicroAPI::Adds<float>(expReg, expReg, one, maskAll);
                AscendC::MicroAPI::Div(sigReg, vregA, expReg, maskAll);
                AscendC::MicroAPI::Mul(outReg, sigReg, vregB, maskAll);

                // Cast back to inType
                if constexpr (IsSameType<inType, float>::value) {
                    AscendC::MicroAPI::DataCopy<inType>(outTypeReg, outReg, maskAll);
                } else if constexpr (IsSameType<inType, half>::value) {
                    AscendC::MicroAPI::Cast<inType, float, CAST_FP32_TO_FP16_NONE>(outTypeReg, outReg, maskAll);
                } else {
                    AscendC::MicroAPI::Cast<inType, float, CAST_FP32_TO_FP16_BF16>(outTypeReg, outReg, maskAll);
                }

                // Store to vectorBuf (DIST_PACK_B32 for tight packing)
                AscendC::MicroAPI::AddrReg outOffset = AscendC::MicroAPI::CreateAddrReg<inType>(i * vfLenFp32);
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    outAddr, outTypeReg, outOffset, maskIn);
            }

            // Tail processing
            if (tailNum > 0) {
                AscendC::MicroAPI::MaskReg maskTail = AscendC::MicroAPI::UpdateMask<float>(tailNum);
                AscendC::MicroAPI::MaskReg maskTailIn = AscendC::MicroAPI::UpdateMask<inType>(tailNum);

                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(regA, regB, aAddr, byteCount);

                AscendC::MicroAPI::Cast<float, inType, CAST_X_TO_FP32_ZERO>(vregA, regA, maskTail);
                AscendC::MicroAPI::Cast<float, inType, CAST_X_TO_FP32_ZERO>(vregB, regB, maskTail);

                AscendC::MicroAPI::Min<float>(vregA, vregA, limitReg, maskTail);
                AscendC::MicroAPI::Min<float>(vregB, vregB, limitReg, maskTail);
                AscendC::MicroAPI::Max<float>(vregB, vregB, negLimitReg, maskTail);
                AscendC::MicroAPI::Adds<float>(vregB, vregB, gluBias, maskTail);

                AscendC::MicroAPI::Muls<float>(tmpReg, vregA, negAlpha, maskTail);
                AscendC::MicroAPI::Exp(expReg, tmpReg, maskTail);
                AscendC::MicroAPI::Adds<float>(expReg, expReg, one, maskTail);
                AscendC::MicroAPI::Div(sigReg, vregA, expReg, maskTail);
                AscendC::MicroAPI::Mul(outReg, sigReg, vregB, maskTail);

                if constexpr (IsSameType<inType, float>::value) {
                    AscendC::MicroAPI::DataCopy<inType>(outTypeReg, outReg, maskTail);
                } else if constexpr (IsSameType<inType, half>::value) {
                    AscendC::MicroAPI::Cast<inType, float, CAST_FP32_TO_FP16_NONE>(outTypeReg, outReg, maskTail);
                } else {
                    AscendC::MicroAPI::Cast<inType, float, CAST_FP32_TO_FP16_BF16>(outTypeReg, outReg, maskTail);
                }

                AscendC::MicroAPI::AddrReg outOffset = AscendC::MicroAPI::CreateAddrReg<inType>(loopTimes * vfLenFp32);
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    outAddr, outTypeReg, outOffset, maskTailIn);
            }
        }

        inXQue_.FreeTensor(xLocal);
    }
}

// ============================================================================
// CopyUb2Ub — UB internal copy: vectorBuf -> outYQue
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::CopyUb2Ub(int64_t curPairs)
{
    LocalTensor<inType> yLocal = outYQue_.AllocTensor<inType>();
    LocalTensor<inType> vecLocal = vectorBuf_.Get<inType>();
    DataCopy(yLocal, vecLocal, curPairs);
    // Ensure the copy completes before EnQue
    outYQue_.EnQue(yLocal);
}

// ============================================================================
// CopyOut — result copy from outYQue to GM
// ============================================================================
template <typename inType, uint64_t isGroup, uint64_t isInterleaved>
__aicore__ inline void ClippedSwigluRegbase<inType, isGroup, isInterleaved>::CopyOut(
    int64_t bBlockOffset, int64_t curBatches, int64_t hBlockOffset, int64_t curPairs)
{
    LocalTensor<inType> yLocal = outYQue_.DeQue<inType>();
    int64_t yGmOffset = bBlockOffset * tl_->dimH + hBlockOffset;

    if constexpr (isInterleaved == 0) {
        // Non-interleaved: block scatter output
        DataCopyPad(yGm_[yGmOffset], yLocal,
            {.blockCount = static_cast<uint16_t>(curBatches),
             .blockLen = static_cast<uint32_t>(curPairs * sizeof(inType)),
             .srcStride = 0,
             .dstStride = static_cast<uint32_t>(tl_->dimH * sizeof(inType))});
    } else {
        // Interleaved: contiguous output (no batch stride)
        DataCopyPad(yGm_[yGmOffset], yLocal,
            {.blockCount = 1,
             .blockLen = static_cast<uint32_t>(curPairs * sizeof(inType)),
             .srcStride = 0,
             .dstStride = 0});
    }

    outYQue_.FreeTensor(yLocal);
}

} // namespace ClippedSwigluOps

#endif
