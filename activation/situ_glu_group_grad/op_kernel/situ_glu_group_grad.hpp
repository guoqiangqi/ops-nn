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
 * \file situ_glu_group_grad.hpp
 * \brief SiTU gated linear unit backward (float32, front-back split).
 *
 * Single template class covering all three dtypes:
 *   - SituGluGroupGradBase<float>        -> fp32 native compute (no Cast)
 *   - SituGluGroupGradBase<half>         -> Cast->float32 compute -> Cast back (CAST_NONE)
 *   - SituGluGroupGradBase<bfloat16_t>   -> Cast->float32 compute -> Cast back (CAST_RINT)
 *
 * Given grad_y (shape [..., h]) and x (shape [..., 2h]), compute grad_x (shape [..., 2h]).
 *
 * Forward:  y = w * situ_a(gate) * up'(up)        (w = optional per-row weight, default 1)
 * Backward: grad_gate = grad_situ_a * s * [(1-t^2) + beta*t*(1-s)] (* w when weight is present)
 *           grad_up    = grad_up_prime * (1 - tanh^2(up/linear_beta))   (linear_beta > 0) (* w)
 *           grad_up    = grad_up_prime                                  (linear_beta <= 0) (* w)
 *           grad_w[n]  = sum_h grad_y[n,h] * situ_a[n,h] * up'[n,h]     (unweighted, optional output)
 *           where:  t = tanh(gate/beta),  s = sigmoid(gate)
 *                    situ_a = beta*t*s,  up' = linear_beta*tanh(up/linear_beta) or up
 *                    grad_situ_a = grad_y * up',  grad_up_prime = grad_y * situ_a
 * Optional group_index (count mode): only the first realBs = min(sum(group_index), batch) rows
 * are computed and written; rows >= realBs are not read and not written.
 * weight / group_index / grad_weight are only supported on Ascend950.
 */
#ifndef OPP_SITU_GLU_GROUP_GRAD_HPP
#define OPP_SITU_GLU_GROUP_GRAD_HPP
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace SituGluGroupGradOps {
using namespace AscendC;
constexpr static int64_t DB_BUFFER = 2;
constexpr static int64_t BLOCK_SIZE = 32;
constexpr static int64_t BLOCK_ELEM = BLOCK_SIZE / sizeof(float);
constexpr static int64_t SWI_FACTOR = 2;
constexpr static int64_t NUM_TMP = 5; // tmp1..tmp5
// Weight CopyIn strategy: tiles with at most this many rows read weights via scalar GM loads,
// larger tiles stage them through a UB queue with one DMA.
constexpr static int64_t WEIGHT_GM_READ_MAX_ROWS = 8;

// Type trait: true when T is bfloat16_t.
// bf16 requires CAST_RINT on all platforms; CAST_NONE produces garbage on non-A2 (e.g. Ascend950).
template <typename T>
struct SituIsBf16 : std::false_type {};
template <>
struct SituIsBf16<bfloat16_t> : std::true_type {};

template <typename T>
class SituGluGroupGradBase {
    static constexpr bool kIsFp32 = std::is_same<T, float>::value;

public:
    __aicore__ inline SituGluGroupGradBase(TPipe* pipe) { pipe_ = pipe; };
    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR gradX,
                                GM_ADDR gradWeight, const SituGluGroupGradTilingData* tilingData);
    __aicore__ inline int64_t AlignBytes(int64_t number);
    __aicore__ inline void Process();
    __aicore__ inline void CalTilingParam();
    __aicore__ inline void ProcessSingleLoop(int64_t gradYOffset, int64_t xOffset, int64_t rowStart);
    __aicore__ inline void CopyIn(int64_t gradYOffset, int64_t xOffset, int64_t rowStart);
    __aicore__ inline void CopyInWeight(int64_t rowStart);
    __aicore__ inline void CopyInShortH(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal, int64_t gradYOffset,
                                        int64_t xOffset);
    __aicore__ inline void CopyInLongH(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal, int64_t gradYOffset,
                                       int64_t xOffset);
    __aicore__ inline void Compute(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal, LocalTensor<float>& tmp1,
                                   LocalTensor<float>& tmp2, LocalTensor<float>& tmp3, LocalTensor<float>& tmp4,
                                   LocalTensor<float>& tmp5, LocalTensor<T>& gradXLocal);
    __aicore__ inline void CopyOut(int64_t xOffset);

private:
    // Common backward compute body. All operands are LocalTensor<float>.
    // gate/up are the forward gate/up values (float).
    // gradY is grad_y (float); reused internally as scratch (1-s, term2, t_u).
    // gradGateOut / gradUpOut receive the final grad_gate / grad_up (float).
    // partial receives grad_y * up' * situ_a (unweighted grad_weight integrand) when hasGradW_ == 1.
    // In the mixed path, gateF is passed as both gate and gradGateOut (safe:
    // gate input is fully consumed before gradGateOut is written).
    __aicore__ inline void GradCore(LocalTensor<float> gate, LocalTensor<float> up, LocalTensor<float> gradY,
                                    LocalTensor<float> tmp1, LocalTensor<float> tmp2, LocalTensor<float> tmp3,
                                    LocalTensor<float> tmp4, LocalTensor<float> tmp5, LocalTensor<float> partial,
                                    LocalTensor<float> gradGateOut, LocalTensor<float> gradUpOut, int64_t n);
    // Exit-style weight multiply: grad_gate / grad_up are scaled by the per-row weight after GradCore,
    // so the GradCore body always works on the raw grad_y (partial must stay unweighted).
    __aicore__ inline void ApplyWeightMul(LocalTensor<float> gateOut, LocalTensor<float> upOut);
    // grad_weight row reduction (hasGradW_ == 1 only).
    // ShortH: rows complete inside one tile -> per-row ReduceSum, direct GM write.
    // LongH: one row spans loopTime_ chunks on the same core -> scalar accumulate across chunks.
    __aicore__ inline void AccumulateGradWeightShortH(int64_t rowStart, LocalTensor<float>& work);
    __aicore__ inline void AccumulateGradWeightLongH(LocalTensor<float>& work);
    __aicore__ inline void WriteGradWeightAcc(int64_t row);
    template <HardEvent EVENT>
    __aicore__ inline void SyncEvent()
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->AllocEventID<EVENT>());
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
        GetTPipePtr()->ReleaseEventID<EVENT>(eventId);
    }

protected:
    GlobalTensor<T> gradYGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> gradXGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> gradWeightGm_;
    GlobalTensor<int64_t> groupIndexGm_;

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, DB_BUFFER> gradYQueue_;
    TQue<QuePosition::VECIN, DB_BUFFER> xQueue_;
    TQue<QuePosition::VECOUT, 1> gradXQueue_;
    TBuf<TPosition::VECCALC> tmpBufs_[NUM_TMP];
    // Cast-path scratch (only InitBuffer'd when T != float; declared unconditionally
    // because TBuf is a thin handle and unused declarations have no UB footprint).
    TBuf<TPosition::VECCALC> gateFBuf_;
    TBuf<TPosition::VECCALC> upFBuf_;
    TBuf<TPosition::VECCALC> gradYFBuf_;
    // Optional-input buffers (only InitBuffer'd when the corresponding flag is set).
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TBuf<TPosition::VECCALC> partialBuf_; // tmp6: unweighted grad_weight integrand

    uint32_t blockIdx_ = GetBlockIdx();
    uint32_t usedCoreNum_ = 0;
    int64_t dimBatchSize_ = 0;
    int64_t dim2H_ = 0;
    int64_t dimH_ = 0;
    int64_t isLongH_ = 0;
    int64_t ubMaxPair_ = 0;
    int64_t blockOffset_ = 0;
    int64_t loopOffset_ = 0;
    int64_t loopTime_ = 0;
    int64_t pairFrontLoop_ = 0;
    int64_t pairLastLoop_ = 0;
    int64_t pairNum_ = 0;
    int64_t batchPreBlock_ = 0;
    int64_t batchFrontBlock_ = 0;
    int64_t ubMaxBatch_ = 0;
    int64_t halfOff_ = 0;
    int64_t xQueSpace_ = 0;
    int64_t gradXQueSpace_ = 0;
    float beta_ = 1.0f;
    float linearBeta_ = 0.0f;
    int64_t activateLeft_ = 1;
    int64_t realBs_ = 0;
    int64_t hasWeight_ = 0;
    int64_t hasGradW_ = 0;
    int64_t groupIndexG_ = 0;
    int64_t curRowStart_ = 0;
    float gradWRowAcc_ = 0.0f;
    const SituGluGroupGradTilingData* tl_ = nullptr;
};

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex,
                                                     GM_ADDR gradX, GM_ADDR gradWeight,
                                                     const SituGluGroupGradTilingData* tilingData)
{
    tl_ = tilingData;
    dimBatchSize_ = tl_->dimBatchSize;
    dim2H_ = tl_->dim2H;
    dimH_ = dim2H_ / SWI_FACTOR;
    isLongH_ = tl_->isLongH;
    ubMaxPair_ = tl_->ubMaxPair;
    beta_ = tl_->beta;
    linearBeta_ = tl_->linearBeta;
    activateLeft_ = tl_->activateLeft;
    hasWeight_ = tl_->hasWeight;
    hasGradW_ = tl_->hasGradW;
    groupIndexG_ = tl_->groupIndexG;

    // Count-mode group_index: realBs = min(sum(group_index), batch). Rows >= realBs are not read/written.
    realBs_ = dimBatchSize_;
    if (groupIndexG_ > 0) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
        int64_t groupSum = 0;
        for (int64_t g = 0; g < groupIndexG_; ++g) {
            groupSum += groupIndexGm_.GetValue(g);
        }
        if (groupSum < 0) {
            groupSum = 0;
        }
        realBs_ = groupSum < dimBatchSize_ ? groupSum : dimBatchSize_;
    }

    xQueSpace_ = SWI_FACTOR * AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(T)));
    halfOff_ = xQueSpace_ / static_cast<int64_t>(sizeof(T)) / SWI_FACTOR;
    gradXQueSpace_ = SWI_FACTOR * AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(T)));

    gradYGm_.SetGlobalBuffer((__gm__ T*)gradY);
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    gradXGm_.SetGlobalBuffer((__gm__ T*)gradX);

    pipe_->InitBuffer(gradYQueue_, DB_BUFFER, AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(T))));
    pipe_->InitBuffer(xQueue_, DB_BUFFER, xQueSpace_);
    pipe_->InitBuffer(gradXQueue_, 1, gradXQueSpace_);
    for (int64_t i = 0; i < NUM_TMP; ++i) {
        pipe_->InitBuffer(tmpBufs_[i], AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(float))));
    }
    if constexpr (!kIsFp32) {
        pipe_->InitBuffer(gateFBuf_, AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(float))));
        pipe_->InitBuffer(upFBuf_, AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(float))));
        pipe_->InitBuffer(gradYFBuf_, AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(float))));
    }
    if (hasWeight_ == 1) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
        int64_t maxRows = (isLongH_ == 1) ? 1 : (ubMaxPair_ / dimH_);
        if (maxRows < 1) {
            maxRows = 1;
        }
        pipe_->InitBuffer(weightQueue_, 1, AlignBytes(maxRows * static_cast<int64_t>(sizeof(float))));
    }
    if (hasGradW_ == 1) {
        gradWeightGm_.SetGlobalBuffer((__gm__ float*)gradWeight);
        pipe_->InitBuffer(partialBuf_, AlignBytes(ubMaxPair_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline int64_t SituGluGroupGradBase<T>::AlignBytes(int64_t number)
{
    return (number + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::Process()
{
    if (realBs_ <= 0 || dim2H_ <= 0) {
        return;
    }
    CalTilingParam();

    if (blockIdx_ < usedCoreNum_) {
        if (isLongH_ == 1) {
            for (int64_t batchIdx = 0; batchIdx < batchPreBlock_; ++batchIdx) {
                int64_t xOffset = blockIdx_ * blockOffset_ + batchIdx * dim2H_;
                int64_t gradYOffset = blockIdx_ * blockOffset_ / SWI_FACTOR + batchIdx * dimH_;
                int64_t rowStart = blockIdx_ * batchFrontBlock_ + batchIdx;
                gradWRowAcc_ = 0.0f;
                for (int64_t loopIdx = 0; loopIdx < loopTime_; ++loopIdx) {
                    pairNum_ = loopIdx == (loopTime_ - 1) ? pairLastLoop_ : pairFrontLoop_;
                    ProcessSingleLoop(gradYOffset, xOffset, rowStart);
                    xOffset += loopOffset_;
                    gradYOffset += loopOffset_;
                }
                if (hasGradW_ == 1) {
                    WriteGradWeightAcc(rowStart);
                }
            }
        } else {
            int64_t xOffset = blockIdx_ * blockOffset_;
            int64_t gradYOffset = blockIdx_ * blockOffset_ / SWI_FACTOR;
            for (int64_t loopIdx = 0; loopIdx < loopTime_; ++loopIdx) {
                pairNum_ = loopIdx == (loopTime_ - 1) ? pairLastLoop_ : pairFrontLoop_;
                int64_t rowStart = blockIdx_ * batchFrontBlock_ + loopIdx * ubMaxBatch_;
                ProcessSingleLoop(gradYOffset, xOffset, rowStart);
                xOffset += loopOffset_;
                gradYOffset += loopOffset_ / SWI_FACTOR;
            }
        }
    }
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CalTilingParam()
{
    int64_t coreNum = tl_->coreNumAll;
    if (coreNum <= 0) {
        coreNum = 1;
    }
    int64_t batchFrontBlock = (realBs_ + coreNum - 1) / coreNum;
    if (batchFrontBlock <= 0) {
        batchFrontBlock = 1;
    }
    batchFrontBlock_ = batchFrontBlock;
    usedCoreNum_ = static_cast<uint32_t>((realBs_ + batchFrontBlock - 1) / batchFrontBlock);
    int64_t batchLastBlock = realBs_ - batchFrontBlock * (usedCoreNum_ - 1);
    batchPreBlock_ = blockIdx_ == (usedCoreNum_ - 1) ? batchLastBlock : batchFrontBlock;
    blockOffset_ = batchFrontBlock * dim2H_;
    if (isLongH_ == 0) {
        ubMaxBatch_ = ubMaxPair_ / dimH_;
        if (ubMaxBatch_ < 1) {
            ubMaxBatch_ = 1;
        }
        loopTime_ = (batchPreBlock_ + ubMaxBatch_ - 1) / ubMaxBatch_;
        int64_t batchLastLoop = batchPreBlock_ - ubMaxBatch_ * (loopTime_ - 1);
        pairFrontLoop_ = ubMaxBatch_ * dimH_;
        pairLastLoop_ = batchLastLoop * dimH_;
        loopOffset_ = ubMaxBatch_ * dim2H_;
    } else {
        loopTime_ = (dimH_ + ubMaxPair_ - 1) / ubMaxPair_;
        pairLastLoop_ = dimH_ - ubMaxPair_ * (loopTime_ - 1);
        pairFrontLoop_ = ubMaxPair_;
        loopOffset_ = ubMaxPair_;
    }
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::ProcessSingleLoop(int64_t gradYOffset, int64_t xOffset,
                                                                  int64_t rowStart)
{
    CopyIn(gradYOffset, xOffset, rowStart);
    LocalTensor<T> gradYLocal = gradYQueue_.DeQue<T>();
    LocalTensor<T> xLocal = xQueue_.DeQue<T>();
    LocalTensor<float> tmp1 = tmpBufs_[0].Get<float>();
    LocalTensor<float> tmp2 = tmpBufs_[1].Get<float>();
    LocalTensor<float> tmp3 = tmpBufs_[2].Get<float>();
    LocalTensor<float> tmp4 = tmpBufs_[3].Get<float>();
    LocalTensor<float> tmp5 = tmpBufs_[4].Get<float>();
    LocalTensor<T> gradXLocal = gradXQueue_.AllocTensor<T>();
    Compute(gradYLocal, xLocal, tmp1, tmp2, tmp3, tmp4, tmp5, gradXLocal);
    gradXQueue_.EnQue<T>(gradXLocal);
    CopyOut(xOffset);
    if (hasGradW_ == 1) {
        if (isLongH_ == 1) {
            AccumulateGradWeightLongH(tmp1);
        } else {
            AccumulateGradWeightShortH(rowStart, tmp1);
        }
    }
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CopyIn(int64_t gradYOffset, int64_t xOffset, int64_t rowStart)
{
    LocalTensor<T> gradYLocal = gradYQueue_.AllocTensor<T>();
    LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
    if (isLongH_ == 0) {
        CopyInShortH(gradYLocal, xLocal, gradYOffset, xOffset);
    } else {
        CopyInLongH(gradYLocal, xLocal, gradYOffset, xOffset);
    }
    gradYQueue_.EnQue(gradYLocal);
    xQueue_.EnQue(xLocal);
    if (hasWeight_ == 1) {
        CopyInWeight(rowStart);
    }
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CopyInWeight(int64_t rowStart)
{
    curRowStart_ = rowStart;
    int64_t rows = (isLongH_ == 1) ? 1 : pairNum_ / dimH_;
    if (rows <= WEIGHT_GM_READ_MAX_ROWS) {
        // Few rows per tile: scalar GM reads beat a tiny DMA + queue event round trip.
        return;
    }
    LocalTensor<float> weightLocal = weightQueue_.AllocTensor<float>();
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = rows * static_cast<int64_t>(sizeof(float));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(weightLocal, weightGm_[rowStart], params, padParams);
    weightQueue_.EnQue(weightLocal);
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CopyInShortH(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal,
                                                             int64_t gradYOffset, int64_t xOffset)
{
    DataCopyPadParams padParams{false, 0, 0, 0};
    // grad_y: contiguous rows of dimH
    DataCopyParams gradYParams;
    gradYParams.blockCount = pairNum_ / dimH_;
    gradYParams.blockLen = dimH_ * sizeof(T);
    gradYParams.srcStride = 0;
    gradYParams.dstStride = 0;
    DataCopyPad(gradYLocal, gradYGm_[gradYOffset], gradYParams, padParams);

    // x: gate + up halves (strided rows, skip up half between rows)
    DataCopyParams xParams;
    xParams.blockCount = pairNum_ / dimH_;
    xParams.blockLen = dimH_ * sizeof(T);
    xParams.srcStride = dimH_ * sizeof(T);
    xParams.dstStride = 0;
    DataCopyPad(xLocal, xGm_[xOffset], xParams, padParams);
    DataCopyPad(xLocal[halfOff_], xGm_[xOffset + dimH_], xParams, padParams);
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CopyInLongH(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal,
                                                            int64_t gradYOffset, int64_t xOffset)
{
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyParams gradYParams;
    gradYParams.blockCount = 1;
    gradYParams.blockLen = pairNum_ * sizeof(T);
    gradYParams.srcStride = 0;
    gradYParams.dstStride = 0;
    DataCopyPad(gradYLocal, gradYGm_[gradYOffset], gradYParams, padParams);

    DataCopyParams xParams;
    xParams.blockCount = 1;
    xParams.blockLen = pairNum_ * sizeof(T);
    xParams.srcStride = 0;
    xParams.dstStride = 0;
    DataCopyPad(xLocal, xGm_[xOffset], xParams, padParams);
    DataCopyPad(xLocal[halfOff_], xGm_[xOffset + dimH_], xParams, padParams);
}

// Common backward compute body. All operands are LocalTensor<float>.
// gate/up: forward gate/up (float). gradY: grad_y (float), reused as scratch.
// gradGateOut / gradUpOut: final grad_gate / grad_up (float).
template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::GradCore(LocalTensor<float> gate, LocalTensor<float> up,
                                                         LocalTensor<float> gradY, LocalTensor<float> tmp1,
                                                         LocalTensor<float> tmp2, LocalTensor<float> tmp3,
                                                         LocalTensor<float> tmp4, LocalTensor<float> tmp5,
                                                         LocalTensor<float> partial, LocalTensor<float> gradGateOut,
                                                         LocalTensor<float> gradUpOut, int64_t n)
{
    // 1. t = tanh(gate / beta)
    Muls(tmp1, gate, 1.0f / beta_, n);
    PipeBarrier<PIPE_V>();
    Tanh(tmp1, tmp1, n);
    PipeBarrier<PIPE_V>();

    // 2. s = sigmoid(gate)
    Sigmoid(tmp2, gate, n);
    PipeBarrier<PIPE_V>();
    // tmp2 = s = sigmoid(gate)

    // 3. situ_a = beta * t * s
    Muls(tmp3, tmp1, beta_, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp3, tmp3, tmp2, n);
    PipeBarrier<PIPE_V>();
    // tmp3 = situ_a

    // 4. t_u = tanh(up / linear_beta) (kept in tmp4). up_prime = linear_beta * t_u is folded into
    //    step 5, so this single tanh is reused for grad_up in step 8 instead of being recomputed.
    if (linearBeta_ > 0.0f) {
        Muls(tmp4, up, 1.0f / linearBeta_, n);
        PipeBarrier<PIPE_V>();
        Tanh(tmp4, tmp4, n);
        PipeBarrier<PIPE_V>();
        // tmp4 = t_u
    }
    // else: up_prime = up (use up directly)

    // 5. grad_situ_a = grad_y * up_prime. up_prime = linear_beta * t_u is materialised before the
    //    multiply (rather than folding linear_beta into grad_y) to keep the rounding order identical to
    //    the pre-optimisation kernel; gradUpOut is free here (up already consumed in step 4).
    if (linearBeta_ > 0.0f) {
        Muls(gradUpOut, tmp4, linearBeta_, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp5, gradY, gradUpOut, n);
        PipeBarrier<PIPE_V>();
    } else {
        Mul(tmp5, gradY, up, n);
        PipeBarrier<PIPE_V>();
    }
    // tmp5 = grad_situ_a

    // 5.5 partial = grad_y * up' * situ_a (unweighted grad_weight integrand; tmp3 still holds situ_a)
    if (hasGradW_ == 1) {
        Mul(partial, tmp5, tmp3, n);
        PipeBarrier<PIPE_V>();
    }

    // 6. grad_up_prime = grad_y * situ_a. With linear_beta > 0 write it to gradY so tmp4 (t_u)
    //    survives; otherwise write to tmp4 (gradY stays free as the step-7 scratch).
    if (linearBeta_ > 0.0f) {
        Mul(gradY, gradY, tmp3, n);
        PipeBarrier<PIPE_V>();
    } else {
        Mul(tmp4, gradY, tmp3, n);
        PipeBarrier<PIPE_V>();
    }

    // 7. grad_gate = grad_situ_a * s * [(1-t^2) + beta*t*(1-s)]
    // (1 - t^2) in tmp3; 1-s / term2 in gradUpOut (scratch; overwritten by grad_up in step 8)
    Mul(tmp3, tmp1, tmp1, n);
    PipeBarrier<PIPE_V>();
    Muls(tmp3, tmp3, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Adds(tmp3, tmp3, 1.0f, n);
    PipeBarrier<PIPE_V>();
    // tmp3 = 1 - t^2

    Muls(gradUpOut, tmp2, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Adds(gradUpOut, gradUpOut, 1.0f, n);
    PipeBarrier<PIPE_V>();
    // gradUpOut = 1 - s

    Mul(gradUpOut, gradUpOut, tmp1, n);
    PipeBarrier<PIPE_V>();
    Muls(gradUpOut, gradUpOut, beta_, n);
    PipeBarrier<PIPE_V>();
    // gradUpOut = beta * t * (1-s) = term2

    Add(tmp3, tmp3, gradUpOut, n);
    PipeBarrier<PIPE_V>();
    // tmp3 = bracket

    Mul(gradGateOut, tmp5, tmp2, n);
    PipeBarrier<PIPE_V>();
    Mul(gradGateOut, gradGateOut, tmp3, n);
    PipeBarrier<PIPE_V>();
    // gradGateOut = grad_gate

    // 8. grad_up = grad_up_prime * (1 - t_u^2), t_u reused from tmp4 (no recompute).
    if (linearBeta_ > 0.0f) {
        Mul(tmp3, tmp4, tmp4, n);
        PipeBarrier<PIPE_V>();
        Muls(tmp3, tmp3, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(tmp3, tmp3, 1.0f, n);
        PipeBarrier<PIPE_V>();
        // tmp3 = 1 - t_u^2
        Mul(gradUpOut, gradY, tmp3, n);
        PipeBarrier<PIPE_V>();
    } else {
        Muls(gradUpOut, tmp4, 1.0f, n);
        PipeBarrier<PIPE_V>();
    }
    // gradUpOut = grad_up
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::Compute(LocalTensor<T>& gradYLocal, LocalTensor<T>& xLocal,
                                                        LocalTensor<float>& tmp1, LocalTensor<float>& tmp2,
                                                        LocalTensor<float>& tmp3, LocalTensor<float>& tmp4,
                                                        LocalTensor<float>& tmp5, LocalTensor<T>& gradXLocal)
{
    int64_t n = pairNum_;
    int64_t gateOff = (activateLeft_ == 1) ? 0 : halfOff_;
    int64_t upOff = (activateLeft_ == 1) ? halfOff_ : 0;
    LocalTensor<float> partial;
    if (hasGradW_ == 1) {
        partial = partialBuf_.Get<float>();
    }

    if constexpr (kIsFp32) {
        // fp32 native path: gate/up from xLocal directly, gradY from gradYLocal,
        // grad_gate / grad_up written directly to gradXLocal
        GradCore(xLocal[gateOff], xLocal[upOff], gradYLocal, tmp1, tmp2, tmp3, tmp4, tmp5, partial, gradXLocal[gateOff],
                 gradXLocal[upOff], n);
        ApplyWeightMul(gradXLocal[gateOff], gradXLocal[upOff]);
        gradYQueue_.FreeTensor(gradYLocal);
        xQueue_.FreeTensor(xLocal);
    } else {
        // mixed precision path (half / bf16): Cast T->float32, compute, Cast float32->T
        LocalTensor<float> gateF = gateFBuf_.Get<float>();
        LocalTensor<float> upF = upFBuf_.Get<float>();
        LocalTensor<float> gradYF = gradYFBuf_.Get<float>();

        // T -> float32 (lossless widening for both half and bf16)
        Cast(gateF, xLocal[gateOff], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(upF, xLocal[upOff], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(gradYF, gradYLocal, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        xQueue_.FreeTensor(xLocal);
        gradYQueue_.FreeTensor(gradYLocal);

        // grad_gate (float) reuses gateF, grad_up (float) reuses upF
        // (safe: gate input fully consumed before grad_gate output is written)
        GradCore(gateF, upF, gradYF, tmp1, tmp2, tmp3, tmp4, tmp5, partial, gateF, upF, n);

        // weight multiply on the float results, before the final Cast
        ApplyWeightMul(gateF, upF);

        // float32 -> T
        // bf16 requires CAST_RINT on all platforms; CAST_NONE produces garbage on non-A2 (e.g. Ascend950)
        if constexpr (SituIsBf16<T>::value) {
            Cast(gradXLocal[gateOff], gateF, RoundMode::CAST_RINT, n);
        } else {
            Cast(gradXLocal[gateOff], gateF, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (SituIsBf16<T>::value) {
            Cast(gradXLocal[upOff], upF, RoundMode::CAST_RINT, n);
        } else {
            Cast(gradXLocal[upOff], upF, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
    }
}

// Exit-style weight multiply (hasWeight_ == 1 only): per-row scalar Muls on both halves.
// ShortH: the tile holds pairNum_/dimH_ whole rows; LongH: the whole tile belongs to one row.
template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::ApplyWeightMul(LocalTensor<float> gateOut, LocalTensor<float> upOut)
{
    if (hasWeight_ == 0) {
        return;
    }
    int64_t rows = (isLongH_ == 1) ? 1 : pairNum_ / dimH_;
    int64_t segLen = (isLongH_ == 1) ? pairNum_ : dimH_;
    if (rows <= WEIGHT_GM_READ_MAX_ROWS) {
        for (int64_t r = 0; r < rows; ++r) {
            float wVal = weightGm_.GetValue(curRowStart_ + r);
            Muls(gateOut[r * segLen], gateOut[r * segLen], wVal, segLen);
            PipeBarrier<PIPE_V>();
            Muls(upOut[r * segLen], upOut[r * segLen], wVal, segLen);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    LocalTensor<float> weightLocal = weightQueue_.DeQue<float>();
    SyncEvent<HardEvent::MTE2_S>();
    for (int64_t r = 0; r < rows; ++r) {
        float wVal = weightLocal.GetValue(r);
        Muls(gateOut[r * segLen], gateOut[r * segLen], wVal, segLen);
        PipeBarrier<PIPE_V>();
        Muls(upOut[r * segLen], upOut[r * segLen], wVal, segLen);
        PipeBarrier<PIPE_V>();
    }
    weightQueue_.FreeTensor(weightLocal);
}

// ShortH grad_weight: each row is complete inside this tile -> per-row ReduceSum of the unweighted
// integrand (in-place at partial[r * dimH], keeping the ReduceSum dst 32B-aligned), then one
// 4B GM write per row (SwigluGroupQuantGrad idiom).
template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::AccumulateGradWeightShortH(int64_t rowStart, LocalTensor<float>& work)
{
    LocalTensor<float> partial = partialBuf_.Get<float>();
    int64_t rows = pairNum_ / dimH_;
    for (int64_t r = 0; r < rows; ++r) {
        ReduceSum<float>(partial[r * dimH_], partial[r * dimH_], work, dimH_);
    }
    SyncEvent<HardEvent::V_MTE3>();
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = sizeof(float);
    params.srcStride = 0;
    params.dstStride = 0;
    for (int64_t r = 0; r < rows; ++r) {
        DataCopyPad(gradWeightGm_[rowStart + r], partial[r * dimH_], params);
    }
    SyncEvent<HardEvent::MTE3_V>();
}

// LongH grad_weight: one row spans loopTime_ chunks on this core -> accumulate the chunk sums in a scalar.
template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::AccumulateGradWeightLongH(LocalTensor<float>& work)
{
    LocalTensor<float> partial = partialBuf_.Get<float>();
    ReduceSum<float>(partial, partial, work, pairNum_);
    SyncEvent<HardEvent::V_S>();
    gradWRowAcc_ += partial.GetValue(0);
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::WriteGradWeightAcc(int64_t row)
{
    LocalTensor<float> staging = partialBuf_.Get<float>();
    SyncEvent<HardEvent::V_S>();
    staging.SetValue(0, gradWRowAcc_);
    SyncEvent<HardEvent::S_MTE3>();
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = sizeof(float);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(gradWeightGm_[row], staging, params);
    SyncEvent<HardEvent::MTE3_V>();
}

template <typename T>
__aicore__ inline void SituGluGroupGradBase<T>::CopyOut(int64_t xOffset)
{
    LocalTensor<T> gradXLocal = gradXQueue_.DeQue<T>();
    DataCopyParams params;
    int64_t gateOff = (activateLeft_ == 1) ? 0 : halfOff_;
    int64_t upOff = (activateLeft_ == 1) ? halfOff_ : 0;
    int64_t gateGmOff = (activateLeft_ == 1) ? 0 : dimH_;
    int64_t upGmOff = (activateLeft_ == 1) ? dimH_ : 0;

    if (isLongH_ == 0) {
        params.blockCount = pairNum_ / dimH_;
        params.blockLen = dimH_ * sizeof(T);
        params.srcStride = 0;
        params.dstStride = dimH_ * sizeof(T);
        DataCopyPad(gradXGm_[xOffset + gateGmOff], gradXLocal[gateOff], params);
        DataCopyPad(gradXGm_[xOffset + upGmOff], gradXLocal[upOff], params);
    } else {
        params.blockCount = 1;
        params.blockLen = pairNum_ * sizeof(T);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(gradXGm_[xOffset + gateGmOff], gradXLocal[gateOff], params);
        DataCopyPad(gradXGm_[xOffset + upGmOff], gradXLocal[upOff], params);
    }
    gradXQueue_.FreeTensor(gradXLocal);
}

} // namespace SituGluGroupGradOps
#endif // OPP_SITU_GLU_GROUP_GRAD_HPP
