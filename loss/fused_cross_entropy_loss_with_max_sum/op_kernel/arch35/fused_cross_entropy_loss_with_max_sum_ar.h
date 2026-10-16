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
 * \file fused_cross_entropy_loss_with_max_sum_ar.h
 * \brief FusedCrossEntropyLossWithMaxSum arch35(regbase) kernel:
 *        loss[b]      = log(sum_exp_logits[b]) - predicted_logits[b]
 *        softmax[b,v] = exp(vocab_parallel_logits[b,v] - logits_max[b]) / sum_exp_logits[b]
 */

#ifndef FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_AR_H
#define FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_AR_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "op_kernel/platform_util.h"
#include "fused_cross_entropy_loss_with_max_sum_tiling_data.h"

namespace FusedCrossEntropyLossWithMaxSumOps {
using namespace AscendC;

constexpr static AscendC::Reg::CastTrait castTraitB16ToFp32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
// Preserve subnormal inputs in the loss logarithm.
constexpr static AscendC::Reg::LogSpecificMode castLogFt32False = {
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::LogAlgo::PRECISION_1ULP_FTZ_FALSE,
};
// Power-of-two scaling keeps the divisor and its reciprocal normal.
constexpr static AscendC::Reg::DivSpecificMode normalizedDivMode = {
    AscendC::Reg::MaskMergeMode::ZEROING,
    false,
    AscendC::DivAlgo::PRECISION_0ULP_FTZ_TRUE,
};

using PrecisionReg = AscendC::Reg::RegTensor<float>;
constexpr AscendC::Reg::CastTrait precisionIntCast = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__aicore__ inline __attribute__((always_inline)) void AddFloatPair(PrecisionReg& ah, PrecisionReg& al, PrecisionReg& bh,
                                                                   PrecisionReg& bl, PrecisionReg& high,
                                                                   PrecisionReg& low, AscendC::Reg::MaskReg& mask)
{
    PrecisionReg sum, v, e, t, u;
    AscendC::Reg::Add(sum, ah, bh, mask);
    AscendC::Reg::Sub(v, sum, ah, mask);
    AscendC::Reg::Sub(t, sum, v, mask);
    AscendC::Reg::Sub(e, ah, t, mask);
    AscendC::Reg::Sub(t, bh, v, mask);
    AscendC::Reg::Add(e, e, t, mask);
    AscendC::Reg::Add(t, al, bl, mask);
    AscendC::Reg::Add(e, e, t, mask);
    AscendC::Reg::Add(high, sum, e, mask);
    AscendC::Reg::Sub(u, high, sum, mask);
    AscendC::Reg::Sub(low, e, u, mask);
}

__aicore__ inline __attribute__((always_inline)) void MulFloatPair(PrecisionReg& ah, PrecisionReg& al, PrecisionReg& bh,
                                                                   PrecisionReg& bl, PrecisionReg& high,
                                                                   PrecisionReg& low, AscendC::Reg::MaskReg& mask)
{
    PrecisionReg product, error, t;
    AscendC::Reg::Mul(product, ah, bh, mask);
    AscendC::Reg::Muls(error, product, -1.0f, mask);
    AscendC::Reg::MulAddDst(error, ah, bh, mask);
    AscendC::Reg::MulAddDst(error, ah, bl, mask);
    AscendC::Reg::MulAddDst(error, al, bh, mask);
    AscendC::Reg::Add(high, product, error, mask);
    AscendC::Reg::Sub(t, high, product, mask);
    AscendC::Reg::Sub(low, error, t, mask);
}

__aicore__ inline __attribute__((always_inline)) void ExpFloatPair(PrecisionReg& input, PrecisionReg& high,
                                                                   PrecisionReg& low, AscendC::Reg::MaskReg& mask)
{
    PrecisionReg n, zero, ch, cl, rh, rl, ph, pl, power1, power2, original, bound, absInput;
    AscendC::Reg::MaskReg valid;
    AscendC::Reg::RegTensor<int32_t> ni, ni1, ni2;
    AscendC::Reg::Duplicate(zero, 0.0f, mask);
    AscendC::Reg::Muls(n, input, 0x1.715476p0f, mask);
    AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(n, n, mask);
    AscendC::Reg::Duplicate(ch, 0x1.62e4300000000p-1f, mask);
    AscendC::Reg::Duplicate(cl, -0x1.05c6100000000p-29f, mask);
    MulFloatPair(n, zero, ch, cl, ph, pl, mask);
    AscendC::Reg::Muls(ph, ph, -1.0f, mask);
    AscendC::Reg::Muls(pl, pl, -1.0f, mask);
    AddFloatPair(input, zero, ph, pl, rh, rl, mask);
    // Degree-11 Taylor polynomial on [-ln(2)/2, ln(2)/2], retaining rounding residuals.
    AscendC::Reg::Duplicate(ph, 0x1.ae64560000000p-26f, mask);
    AscendC::Reg::Duplicate(pl, 0x1.fd51380000000p-52f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.27e4fc0000000p-22f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.71de3a0000000p-19f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.a01a020000000p-16f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.a01a020000000p-13f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.6c16c20000000p-10f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    AscendC::Reg::Duplicate(ch, 0x1.1111120000000p-7f, mask);
    AscendC::Reg::MulAddDst(ch, ph, rh, mask);
    ph = ch;
    AscendC::Reg::Duplicate(pl, 0.0f, mask);
    MulFloatPair(ph, pl, rh, rl, ph, pl, mask);
    AscendC::Reg::Duplicate(ch, 0x1.5555560000000p-5f, mask);
    AscendC::Reg::Duplicate(cl, -0x1.5555560000000p-30f, mask);
    AddFloatPair(ph, pl, ch, cl, ph, pl, mask);
    MulFloatPair(ph, pl, rh, rl, ph, pl, mask);
    AscendC::Reg::Duplicate(ch, 0x1.5555560000000p-3f, mask);
    AscendC::Reg::Duplicate(cl, -0x1.5555560000000p-28f, mask);
    AddFloatPair(ph, pl, ch, cl, ph, pl, mask);
    MulFloatPair(ph, pl, rh, rl, ph, pl, mask);
    AscendC::Reg::Duplicate(ch, 0x1.0000000000000p-1f, mask);
    AscendC::Reg::Duplicate(cl, 0x0.0p+0f, mask);
    AddFloatPair(ph, pl, ch, cl, ph, pl, mask);
    MulFloatPair(ph, pl, rh, rl, ph, pl, mask);
    AscendC::Reg::Duplicate(ch, 0x1.0000000000000p+0f, mask);
    AscendC::Reg::Duplicate(cl, 0x0.0p+0f, mask);
    AddFloatPair(ph, pl, ch, cl, ph, pl, mask);
    MulFloatPair(ph, pl, rh, rl, ph, pl, mask);
    AscendC::Reg::Duplicate(ch, 0x1.0000000000000p+0f, mask);
    AscendC::Reg::Duplicate(cl, 0x0.0p+0f, mask);
    AddFloatPair(ph, pl, ch, cl, ph, pl, mask);
    AscendC::Reg::Cast<int32_t, float, precisionIntCast>(ni, n, mask);
    AscendC::Reg::ShiftRights(ni1, ni, static_cast<int16_t>(1), mask);
    AscendC::Reg::Sub(ni2, ni, ni1, mask);
    AscendC::Reg::Adds(ni1, ni1, 127, mask);
    AscendC::Reg::Adds(ni2, ni2, 127, mask);
    AscendC::Reg::ShiftLefts(ni1, ni1, static_cast<int16_t>(23), mask);
    AscendC::Reg::ShiftLefts(ni2, ni2, static_cast<int16_t>(23), mask);
    power1.reg[0] = (vector_f32)ni1.reg[0];
    power2.reg[0] = (vector_f32)ni2.reg[0];
    AscendC::Reg::Mul(ph, ph, power1, mask);
    AscendC::Reg::Mul(pl, pl, power1, mask);
    AscendC::Reg::Mul(ph, ph, power2, mask);
    AscendC::Reg::Mul(pl, pl, power2, mask);
    AscendC::Reg::Exp(original, input, mask);
    AscendC::Reg::Abs(absInput, input, mask);
    AscendC::Reg::Duplicate(bound, 80.0f, mask);
    AscendC::Reg::Compare<float, CMPMODE::LE>(valid, absInput, bound, mask);
    AscendC::Reg::Select(high, ph, original, valid);
    AscendC::Reg::Select(low, pl, zero, valid);
}

__aicore__ inline __attribute__((always_inline)) void ComputeAccurateLoss(PrecisionReg& result, PrecisionReg& sum,
                                                                          PrecisionReg& predicted,
                                                                          AscendC::Reg::MaskReg& mask)
{
    PrecisionReg rawLog, rawLoss, absSum, bound, scale, one, shift, shiftHi, shiftLo, scaled, estimate;
    PrecisionReg expHi, expLo, residual, correction, temp, zero, lossHi, lossLo, negPred, magnitude;
    AscendC::Reg::MaskReg lowMask, highMask, cancellation;
    AscendC::Reg::Log<float, &castLogFt32False>(rawLog, sum, mask);
    AscendC::Reg::Sub(rawLoss, rawLog, predicted, mask);
    AscendC::Reg::Duplicate(one, 1.0f, mask);
    AscendC::Reg::Duplicate(zero, 0.0f, mask);
    AscendC::Reg::Abs(absSum, sum, mask);
    AscendC::Reg::Duplicate(bound, 0x1p-64f, mask);
    AscendC::Reg::Compare<float, CMPMODE::LT>(lowMask, absSum, bound, mask);
    AscendC::Reg::Duplicate(bound, 0x1p64f, mask);
    AscendC::Reg::Compare<float, CMPMODE::GT>(highMask, absSum, bound, mask);
    AscendC::Reg::Select(scale, bound, one, lowMask);
    AscendC::Reg::Duplicate(bound, 0x1p-64f, mask);
    AscendC::Reg::Select(scale, bound, scale, highMask);
    AscendC::Reg::Duplicate(bound, -64.0f, mask);
    AscendC::Reg::Select(shift, bound, zero, lowMask);
    AscendC::Reg::Duplicate(bound, 64.0f, mask);
    AscendC::Reg::Select(shift, bound, shift, highMask);
    AscendC::Reg::Muls(shiftHi, shift, 0x1.62e4300000000p-1f, mask);
    AscendC::Reg::Muls(shiftLo, shift, -0x1.05c6100000000p-29f, mask);
    AscendC::Reg::Mul(scaled, sum, scale, mask);
    AscendC::Reg::Log<float, &castLogFt32False>(estimate, scaled, mask);
    ExpFloatPair(estimate, expHi, expLo, mask);
    AscendC::Reg::Sub(residual, scaled, expHi, mask);
    AscendC::Reg::Sub(residual, residual, expLo, mask);
    AscendC::Reg::Div<float, &normalizedDivMode>(correction, residual, expHi, mask);
    AscendC::Reg::Muls(temp, correction, -0.5f, mask);
    AscendC::Reg::MulAddDst(correction, temp, correction, mask);
    AddFloatPair(estimate, correction, shiftHi, shiftLo, lossHi, lossLo, mask);
    AscendC::Reg::Muls(negPred, predicted, -1.0f, mask);
    AddFloatPair(lossHi, lossLo, negPred, zero, lossHi, lossLo, mask);
    AscendC::Reg::Add(result, lossHi, lossLo, mask);
    // Use the compensated result when cancellation loses at least three leading bits.
    AscendC::Reg::Abs(magnitude, rawLog, mask);
    AscendC::Reg::Abs(temp, predicted, mask);
    AscendC::Reg::Max(magnitude, magnitude, temp, mask);
    AscendC::Reg::Muls(magnitude, magnitude, 0.125f, mask);
    AscendC::Reg::Abs(temp, rawLoss, mask);
    AscendC::Reg::Compare<float, CMPMODE::LT>(cancellation, temp, magnitude, mask);
    AscendC::Reg::Select(result, result, rawLoss, cancellation);
}

template <typename T, bool fullPath>
class FusedCrossEntropyLossWithMaxSumRegBase {
public:
    __aicore__ inline FusedCrossEntropyLossWithMaxSumRegBase() = default;

    __aicore__ inline void Init(GM_ADDR logitsMax, GM_ADDR sumExpLogits, GM_ADDR predictedLogits,
                                GM_ADDR vocabParallelLogits, GM_ADDR loss, GM_ADDR softmaxLogits,
                                const FusedCrossEntropyLossWithMaxSumRegBaseTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // 完整路径：loss + softmax
    __aicore__ inline void ProcessFull();
    __aicore__ inline void ProcessRowTile(int64_t rowBase, int64_t aRows);
    __aicore__ inline void CopyInScalar(const LocalTensor<float>& ub, const GlobalTensor<float>& gm, int64_t offset,
                                        int64_t len);
    __aicore__ inline void ComputeLossInvSum(const LocalTensor<float>& sumExpUb, const LocalTensor<float>& predictedUb,
                                             const LocalTensor<float>& lossUb, const LocalTensor<float>& invSumUb,
                                             int64_t aRows);
    __aicore__ inline void CopyInVocabTile(const LocalTensor<T>& ub, int64_t rowBase, int64_t vOff, int64_t aRows,
                                           int64_t vCur);
    __aicore__ inline void ComputeSoftmaxTile(const LocalTensor<T>& vocabUb, const LocalTensor<float>& outUb,
                                              const LocalTensor<float>& maxUb, const LocalTensor<float>& invSumUb,
                                              int64_t aRows, int64_t vCur);
    __aicore__ inline void CopyOutSoftmaxTile(const LocalTensor<float>& ub, int64_t rowBase, int64_t vOff,
                                              int64_t aRows, int64_t vCur);
    __aicore__ inline void ComputeSoftmaxValue(AscendC::Reg::RegTensor<float>& value,
                                               AscendC::Reg::RegTensor<float>& lowValue,
                                               AscendC::Reg::RegTensor<float>& reciprocal,
                                               AscendC::Reg::RegTensor<float>& scale,
                                               AscendC::Reg::RegTensor<float>& negativeDenominator,
                                               AscendC::Reg::MaskReg& mask);
    // 省显存路径：仅loss
    __aicore__ inline void ProcessMemory();
    __aicore__ inline void ComputeLossChunk(const LocalTensor<float>& sumExpUb, const LocalTensor<float>& predictedUb,
                                            const LocalTensor<float>& lossUb, int64_t len);
    __aicore__ inline void LoadVocabToFp32(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                           AscendC::Reg::MaskReg& preg, uint32_t offset);

private:
    static constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);
    static constexpr int64_t A_PER_LOOP = FUSED_CE_MAX_SUM_A_PER_LOOP;
    static constexpr uint32_t UB_BLOCK_SIZE = 32U;
    static constexpr uint32_t SCALAR_BUF_BYTES = VL_FP32 * sizeof(float);

    static_assert(3 * A_PER_LOOP <= VL_FP32, "Reciprocal metadata must fit in the scalar buffer");

    TPipe* pipe_ = nullptr;
    const FusedCrossEntropyLossWithMaxSumRegBaseTilingData* tl_ = nullptr;

    GlobalTensor<T> vocabGm_;
    GlobalTensor<float> logitsMaxGm_;
    GlobalTensor<float> sumExpGm_;
    GlobalTensor<float> predictedGm_;
    GlobalTensor<float> softmaxGm_;
    GlobalTensor<float> lossGm_;

    // 完整路径buffer
    TQue<QuePosition::VECIN, 2> vocabQue_;
    TQue<QuePosition::VECOUT, 2> softmaxQue_;
    TQue<QuePosition::VECIN, 1> logitsMaxQue_;
    TQue<QuePosition::VECIN, 1> sumExpScalarQue_;
    TQue<QuePosition::VECIN, 1> predictedScalarQue_;
    TQue<QuePosition::VECOUT, 1> lossScalarQue_;
    // Packed row vectors: reciprocal, scale, and negative scaled denominator.
    TBuf<> invSumBuf_;
    // 省显存路径buffer
    TQue<QuePosition::VECIN, 2> sumExpQue_;
    TQue<QuePosition::VECIN, 2> predictedQue_;
    TQue<QuePosition::VECOUT, 2> lossQue_;

    int64_t myRows_ = 0;
    int64_t rowStart_ = 0;
    int64_t vPartIdx_ = 0; // v切分时本核在一行内负责的v分片序号（0..vCores-1），不切分恒为0
};

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::Init(
    GM_ADDR logitsMax, GM_ADDR sumExpLogits, GM_ADDR predictedLogits, GM_ADDR vocabParallelLogits, GM_ADDR loss,
    GM_ADDR softmaxLogits, const FusedCrossEntropyLossWithMaxSumRegBaseTilingData* tilingData, TPipe* pipe)
{
    pipe_ = pipe;
    tl_ = tilingData;
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    // v切分时blockIdx按（行块, v分片）二维排布：blockIdx = rowBlockIdx * vCores + vPartIdx
    int64_t rowBlockIdx = tl_->vCores > 1 ? blockIdx / tl_->vCores : blockIdx;
    vPartIdx_ = tl_->vCores > 1 ? blockIdx % tl_->vCores : 0;
    if (rowBlockIdx < tl_->formerCoreNum) {
        myRows_ = tl_->formerRows;
        rowStart_ = rowBlockIdx * tl_->formerRows;
    } else {
        myRows_ = tl_->latterRows;
        rowStart_ = tl_->formerCoreNum * tl_->formerRows + (rowBlockIdx - tl_->formerCoreNum) * tl_->latterRows;
    }

    sumExpGm_.SetGlobalBuffer((__gm__ float*)sumExpLogits);
    predictedGm_.SetGlobalBuffer((__gm__ float*)predictedLogits);
    lossGm_.SetGlobalBuffer((__gm__ float*)loss);
    if constexpr (fullPath) {
        vocabGm_.SetGlobalBuffer((__gm__ T*)vocabParallelLogits);
        logitsMaxGm_.SetGlobalBuffer((__gm__ float*)logitsMax);
        softmaxGm_.SetGlobalBuffer((__gm__ float*)softmaxLogits);
        pipe_->InitBuffer(vocabQue_, 2, A_PER_LOOP * tl_->vPerLoop * sizeof(T));
        pipe_->InitBuffer(softmaxQue_, 2, A_PER_LOOP * tl_->vPerLoop * sizeof(float));
        pipe_->InitBuffer(logitsMaxQue_, 1, SCALAR_BUF_BYTES);
        pipe_->InitBuffer(sumExpScalarQue_, 1, SCALAR_BUF_BYTES);
        pipe_->InitBuffer(predictedScalarQue_, 1, SCALAR_BUF_BYTES);
        pipe_->InitBuffer(lossScalarQue_, 1, SCALAR_BUF_BYTES);
        pipe_->InitBuffer(invSumBuf_, SCALAR_BUF_BYTES);
    } else {
        pipe_->InitBuffer(sumExpQue_, 2, tl_->elementsNumber * sizeof(float));
        pipe_->InitBuffer(predictedQue_, 2, tl_->elementsNumber * sizeof(float));
        pipe_->InitBuffer(lossQue_, 2, tl_->elementsNumber * sizeof(float));
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::Process()
{
    if (myRows_ <= 0) {
        return;
    }
    if constexpr (fullPath) {
        ProcessFull();
    } else {
        ProcessMemory();
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ProcessFull()
{
    int64_t aLoops = ops::CeilDiv(myRows_, A_PER_LOOP);
    for (int64_t i = 0; i < aLoops; i++) {
        int64_t rowBase = rowStart_ + i * A_PER_LOOP;
        int64_t aRows = (i == aLoops - 1) ? (myRows_ - i * A_PER_LOOP) : A_PER_LOOP;
        ProcessRowTile(rowBase, aRows);
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ProcessRowTile(int64_t rowBase,
                                                                                           int64_t aRows)
{
    // 1. 搬入本行块的 logits_max / sum_exp_logits / predicted_logits 标量行向量
    LocalTensor<float> maxUb = logitsMaxQue_.AllocTensor<float>();
    LocalTensor<float> sumUb = sumExpScalarQue_.AllocTensor<float>();
    LocalTensor<float> predUb = predictedScalarQue_.AllocTensor<float>();
    CopyInScalar(maxUb, logitsMaxGm_, rowBase, aRows);
    CopyInScalar(sumUb, sumExpGm_, rowBase, aRows);
    CopyInScalar(predUb, predictedGm_, rowBase, aRows);
    logitsMaxQue_.EnQue(maxUb);
    sumExpScalarQue_.EnQue(sumUb);
    predictedScalarQue_.EnQue(predUb);
    maxUb = logitsMaxQue_.DeQue<float>();
    sumUb = sumExpScalarQue_.DeQue<float>();
    predUb = predictedScalarQue_.DeQue<float>();

    // 2. Compute loss and the scaled reciprocal metadata used by softmax.
    // Each V partition needs the metadata; only partition zero writes loss.
    LocalTensor<float> invSumUb = invSumBuf_.Get<float>();
    LocalTensor<float> lossUb = lossScalarQue_.AllocTensor<float>();
    ComputeLossInvSum(sumUb, predUb, lossUb, invSumUb, aRows);
    lossScalarQue_.EnQue(lossUb);
    lossUb = lossScalarQue_.DeQue<float>();
    if (vPartIdx_ == 0) {
        DataCopyExtParams lossCopyParams{1, static_cast<uint32_t>(aRows * sizeof(float)), 0, 0, 0};
        DataCopyPad(lossGm_[rowBase], lossUb, lossCopyParams);
    }
    lossScalarQue_.FreeTensor(lossUb);

    // 3. Compute softmax for this V partition using compensated division.
    int64_t vBegin = vPartIdx_ * tl_->vChunk;
    int64_t vEnd = (vBegin + tl_->vChunk) < tl_->vLen ? (vBegin + tl_->vChunk) : tl_->vLen;
    int64_t vLoops = ops::CeilDiv(vEnd - vBegin, tl_->vPerLoop);
    for (int64_t v = 0; v < vLoops; v++) {
        int64_t vOff = vBegin + v * tl_->vPerLoop;
        int64_t vCur = (v == vLoops - 1) ? (vEnd - vOff) : tl_->vPerLoop;
        LocalTensor<T> vocabUb = vocabQue_.AllocTensor<T>();
        CopyInVocabTile(vocabUb, rowBase, vOff, aRows, vCur);
        vocabQue_.EnQue(vocabUb);
        vocabUb = vocabQue_.DeQue<T>();

        LocalTensor<float> outUb = softmaxQue_.AllocTensor<float>();
        ComputeSoftmaxTile(vocabUb, outUb, maxUb, invSumUb, aRows, vCur);
        vocabQue_.FreeTensor(vocabUb);

        softmaxQue_.EnQue(outUb);
        outUb = softmaxQue_.DeQue<float>();
        CopyOutSoftmaxTile(outUb, rowBase, vOff, aRows, vCur);
        softmaxQue_.FreeTensor(outUb);
    }

    logitsMaxQue_.FreeTensor(maxUb);
    sumExpScalarQue_.FreeTensor(sumUb);
    predictedScalarQue_.FreeTensor(predUb);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::CopyInScalar(const LocalTensor<float>& ub,
                                                                                         const GlobalTensor<float>& gm,
                                                                                         int64_t offset, int64_t len)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(ub, gm[offset], copyParams, padParams);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeLossInvSum(
    const LocalTensor<float>& sumExpUb, const LocalTensor<float>& predictedUb, const LocalTensor<float>& lossUb,
    const LocalTensor<float>& invSumUb, int64_t aRows)
{
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumExpUb.GetPhyAddr();
    __ubuf__ float* predAddr = (__ubuf__ float*)predictedUb.GetPhyAddr();
    __ubuf__ float* lossAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    __ubuf__ float* invAddr = (__ubuf__ float*)invSumUb.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t count = static_cast<uint32_t>(aRows);
        AscendC::Reg::RegTensor<float> sumReg, predReg, logReg, oneReg, invReg;
        AscendC::Reg::RegTensor<float> absSumReg, boundLow, boundHigh, scaleUp, scaleDown, scaleReg, scaledSum, negSum;
        AscendC::Reg::MaskReg lowMask, highMask;
        AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::DataCopy(sumReg, sumAddr);
        AscendC::Reg::DataCopy(predReg, predAddr);
        ComputeAccurateLoss(logReg, sumReg, predReg, pMask);
        AscendC::Reg::DataCopy(lossAddr, logReg, pMask);
        AscendC::Reg::Duplicate(oneReg, 1.0f, pMask);
        // Normalize by exact powers of two before taking the reciprocal.
        // This also handles subnormal sum_exp without an intermediate infinity.
        AscendC::Reg::Abs(absSumReg, sumReg, pMask);
        AscendC::Reg::Duplicate(boundLow, 0x1p-64f, pMask);
        AscendC::Reg::Duplicate(boundHigh, 0x1p64f, pMask);
        AscendC::Reg::Duplicate(scaleUp, 0x1p64f, pMask);
        AscendC::Reg::Duplicate(scaleDown, 0x1p-64f, pMask);
        AscendC::Reg::Compare<float, CMPMODE::LT>(lowMask, absSumReg, boundLow, pMask);
        AscendC::Reg::Compare<float, CMPMODE::GT>(highMask, absSumReg, boundHigh, pMask);
        AscendC::Reg::Select(scaleReg, scaleUp, oneReg, lowMask);
        AscendC::Reg::Select(scaleReg, scaleDown, scaleReg, highMask);
        AscendC::Reg::Mul(scaledSum, sumReg, scaleReg, pMask);
        AscendC::Reg::Div<float, &normalizedDivMode>(invReg, oneReg, scaledSum, pMask);
        AscendC::Reg::Muls(negSum, scaledSum, -1.0f, pMask);
        AscendC::Reg::DataCopy(invAddr, invReg, pMask);
        AscendC::Reg::DataCopy(invAddr + A_PER_LOOP, scaleReg, pMask);
        AscendC::Reg::DataCopy(invAddr + 2 * A_PER_LOOP, negSum, pMask);
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::CopyInVocabTile(const LocalTensor<T>& ub,
                                                                                            int64_t rowBase,
                                                                                            int64_t vOff, int64_t aRows,
                                                                                            int64_t vCur)
{
    // GM行距为vLen，UB行距为vPerLoop（32B对齐）
    int64_t blockLen = vCur * static_cast<int64_t>(sizeof(T));
    DataCopyExtParams copyParams{};
    copyParams.blockCount = static_cast<uint16_t>(aRows);
    copyParams.blockLen = static_cast<uint32_t>(blockLen);
    copyParams.srcStride = static_cast<uint32_t>((tl_->vLen - vCur) * sizeof(T));
    copyParams.dstStride = static_cast<uint32_t>((tl_->vPerLoop * static_cast<int64_t>(sizeof(T)) -
                                                  ops::Aligned(blockLen, static_cast<int64_t>(UB_BLOCK_SIZE))) /
                                                 static_cast<int64_t>(UB_BLOCK_SIZE));
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(ub, vocabGm_[rowBase * tl_->vLen + vOff], copyParams, padParams);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::LoadVocabToFp32(
    __ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T> b16Reg;
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, src + offset);
        AscendC::Reg::Cast<float, T, castTraitB16ToFp32>(dst, b16Reg, preg);
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeSoftmaxValue(
    AscendC::Reg::RegTensor<float>& value, AscendC::Reg::RegTensor<float>& lowValue,
    AscendC::Reg::RegTensor<float>& reciprocal, AscendC::Reg::RegTensor<float>& scale,
    AscendC::Reg::RegTensor<float>& negativeDenominator, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> product, residual, corrected, expLow, factor, factorLow, temp, zero;
    AscendC::Reg::MaskReg correctionMask, largeExponent;
    AscendC::Reg::Duplicate(temp, 80.0f, mask);
    AscendC::Reg::Compare<float, CMPMODE::GT>(largeExponent, value, temp, mask);
    // exp(x/2) / sum * exp(x/2) avoids overflowing exp(x) before division.
    AscendC::Reg::Muls(temp, value, 0.5f, mask);
    AscendC::Reg::Select(value, temp, value, largeExponent);
    AscendC::Reg::Muls(temp, lowValue, 0.5f, mask);
    AscendC::Reg::Select(lowValue, temp, lowValue, largeExponent);
    ExpFloatPair(value, value, expLow, mask);
    AscendC::Reg::MulAddDst(expLow, value, lowValue, mask);
    AscendC::Reg::Duplicate(temp, 1.0f, mask);
    AscendC::Reg::Duplicate(zero, 0.0f, mask);
    AscendC::Reg::Select(factor, value, temp, largeExponent);
    AscendC::Reg::Select(factorLow, expLow, zero, largeExponent);
    AscendC::Reg::Mul(product, value, reciprocal, mask);
    residual = value;
    // FMA retains the quotient residual that a separate multiply/subtract loses.
    AscendC::Reg::MulAddDst(residual, product, negativeDenominator, mask);
    AscendC::Reg::Add(residual, residual, expLow, mask);
    corrected = product;
    AscendC::Reg::MulAddDst(corrected, residual, reciprocal, mask);
    // Keep the original IEEE result when correction encounters inf - inf.
    AscendC::Reg::Compare<float, CMPMODE::EQ>(correctionMask, corrected, corrected, mask);
    AscendC::Reg::Select(value, corrected, product, correctionMask);
    AscendC::Reg::Mul(value, value, scale, mask);
    AscendC::Reg::Mul(product, value, factor, mask);
    corrected = product;
    AscendC::Reg::MulAddDst(corrected, value, factorLow, mask);
    AscendC::Reg::Compare<float, CMPMODE::EQ>(correctionMask, corrected, corrected, mask);
    AscendC::Reg::Select(value, corrected, product, correctionMask);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeSoftmaxTile(
    const LocalTensor<T>& vocabUb, const LocalTensor<float>& outUb, const LocalTensor<float>& maxUb,
    const LocalTensor<float>& invSumUb, int64_t aRows, int64_t vCur)
{
    __ubuf__ T* vocabAddr = (__ubuf__ T*)vocabUb.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outUb.GetPhyAddr();
    __ubuf__ float* maxAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    __ubuf__ float* invAddr = (__ubuf__ float*)invSumUb.GetPhyAddr();
    uint16_t aRowsU16 = static_cast<uint16_t>(aRows);
    // vPerLoop按VL_FP32对齐，满块迭代复用编译期生成的满掩码；尾块写成0/1次迭代的for，避免VF内if分支
    uint16_t fullLoops = static_cast<uint16_t>(vCur / static_cast<int64_t>(VL_FP32));
    uint16_t totalLoops = static_cast<uint16_t>(ops::CeilDiv(vCur, static_cast<int64_t>(VL_FP32)));
    uint32_t tailCount = static_cast<uint32_t>(vCur) - fullLoops * VL_FP32;
    uint32_t rowStride = static_cast<uint32_t>(tl_->vPerLoop);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> maxReg, invReg, xReg, yReg, scaleReg, negSumReg, lowReg, zeroReg, negativeMax;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t j = 0; j < aRowsU16; j++) {
            // Broadcast the maximum and scaled division metadata for this row.
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, maxAddr + j);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(invReg, invAddr + j);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scaleReg, invAddr + A_PER_LOOP + j);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(negSumReg,
                                                                                invAddr + 2 * A_PER_LOOP + j);
            AscendC::Reg::Duplicate(zeroReg, 0.0f, fullMask);
            AscendC::Reg::Muls(negativeMax, maxReg, -1.0f, fullMask);
            uint32_t offset = j * rowStride;
            for (uint16_t i = 0; i < fullLoops; i++) {
                LoadVocabToFp32(vocabAddr, xReg, fullMask, offset);
                AddFloatPair(xReg, zeroReg, negativeMax, zeroReg, yReg, lowReg, fullMask);
                AscendC::Reg::Sub(yReg, xReg, maxReg, fullMask);
                ComputeSoftmaxValue(yReg, lowReg, invReg, scaleReg, negSumReg, fullMask);
                AscendC::Reg::DataCopy(outAddr + offset, yReg, fullMask);
                offset += VL_FP32;
            }
            for (uint16_t i = fullLoops; i < totalLoops; i++) {
                uint32_t tail = tailCount;
                AscendC::Reg::MaskReg tailMask = AscendC::Reg::UpdateMask<float>(tail);
                LoadVocabToFp32(vocabAddr, xReg, tailMask, offset);
                AddFloatPair(xReg, zeroReg, negativeMax, zeroReg, yReg, lowReg, tailMask);
                AscendC::Reg::Sub(yReg, xReg, maxReg, tailMask);
                ComputeSoftmaxValue(yReg, lowReg, invReg, scaleReg, negSumReg, tailMask);
                AscendC::Reg::DataCopy(outAddr + offset, yReg, tailMask);
            }
        }
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::CopyOutSoftmaxTile(
    const LocalTensor<float>& ub, int64_t rowBase, int64_t vOff, int64_t aRows, int64_t vCur)
{
    // UB行距为vPerLoop，GM行距为vLen
    int64_t blockLen = vCur * static_cast<int64_t>(sizeof(float));
    DataCopyExtParams copyParams{};
    copyParams.blockCount = static_cast<uint16_t>(aRows);
    copyParams.blockLen = static_cast<uint32_t>(blockLen);
    copyParams.dstStride = (tl_->vLen - vCur) * static_cast<int64_t>(sizeof(float));
    copyParams.srcStride = static_cast<uint32_t>((tl_->vPerLoop * static_cast<int64_t>(sizeof(float)) -
                                                  ops::Aligned(blockLen, static_cast<int64_t>(UB_BLOCK_SIZE))) /
                                                 static_cast<int64_t>(UB_BLOCK_SIZE));
    DataCopyPad(softmaxGm_[rowBase * tl_->vLen + vOff], ub, copyParams);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ProcessMemory()
{
    int64_t loops = ops::CeilDiv(myRows_, tl_->elementsNumber);
    for (int64_t i = 0; i < loops; i++) {
        int64_t offset = rowStart_ + i * tl_->elementsNumber;
        int64_t len = (i == loops - 1) ? (myRows_ - i * tl_->elementsNumber) : tl_->elementsNumber;

        LocalTensor<float> sumUb = sumExpQue_.AllocTensor<float>();
        LocalTensor<float> predUb = predictedQue_.AllocTensor<float>();
        CopyInScalar(sumUb, sumExpGm_, offset, len);
        CopyInScalar(predUb, predictedGm_, offset, len);
        sumExpQue_.EnQue(sumUb);
        predictedQue_.EnQue(predUb);
        sumUb = sumExpQue_.DeQue<float>();
        predUb = predictedQue_.DeQue<float>();

        LocalTensor<float> lossUb = lossQue_.AllocTensor<float>();
        ComputeLossChunk(sumUb, predUb, lossUb, len);
        sumExpQue_.FreeTensor(sumUb);
        predictedQue_.FreeTensor(predUb);

        lossQue_.EnQue(lossUb);
        lossUb = lossQue_.DeQue<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        DataCopyPad(lossGm_[offset], lossUb, copyParams);
        lossQue_.FreeTensor(lossUb);
    }
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeLossChunk(
    const LocalTensor<float>& sumExpUb, const LocalTensor<float>& predictedUb, const LocalTensor<float>& lossUb,
    int64_t len)
{
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumExpUb.GetPhyAddr();
    __ubuf__ float* predAddr = (__ubuf__ float*)predictedUb.GetPhyAddr();
    __ubuf__ float* lossAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    // elementsNumber按VL_FP32对齐，满块迭代复用编译期生成的满掩码；尾块写成0/1次迭代的for，避免VF内if分支
    uint16_t fullLoops = static_cast<uint16_t>(len / static_cast<int64_t>(VL_FP32));
    uint16_t totalLoops = static_cast<uint16_t>(ops::CeilDiv(len, static_cast<int64_t>(VL_FP32)));
    uint32_t tailCount = static_cast<uint32_t>(len) - fullLoops * VL_FP32;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> sumReg, predReg, logReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        uint32_t offset = 0;
        for (uint16_t i = 0; i < fullLoops; i++) {
            AscendC::Reg::DataCopy(sumReg, sumAddr + offset);
            AscendC::Reg::DataCopy(predReg, predAddr + offset);
            ComputeAccurateLoss(logReg, sumReg, predReg, fullMask);
            AscendC::Reg::DataCopy(lossAddr + offset, logReg, fullMask);
            offset += VL_FP32;
        }
        for (uint16_t i = fullLoops; i < totalLoops; i++) {
            uint32_t tail = tailCount;
            AscendC::Reg::MaskReg tailMask = AscendC::Reg::UpdateMask<float>(tail);
            AscendC::Reg::DataCopy(sumReg, sumAddr + offset);
            AscendC::Reg::DataCopy(predReg, predAddr + offset);
            ComputeAccurateLoss(logReg, sumReg, predReg, tailMask);
            AscendC::Reg::DataCopy(lossAddr + offset, logReg, tailMask);
        }
    }
}

} // namespace FusedCrossEntropyLossWithMaxSumOps
#endif // FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_AR_H
