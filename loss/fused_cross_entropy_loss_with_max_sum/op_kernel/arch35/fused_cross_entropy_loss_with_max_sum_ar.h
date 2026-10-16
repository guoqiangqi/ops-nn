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
#include "adv_api/activation/simplesoftmax.h"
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
constexpr static AscendC::Reg::CastTrait exponentIntCast = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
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
    __aicore__ inline void ComputeLossAndScale(const LocalTensor<float>& sumExpUb,
                                               const LocalTensor<float>& predictedUb, const LocalTensor<float>& lossUb,
                                               const LocalTensor<float>& sumScaleUb, int64_t aRows);
    __aicore__ inline void CopyInVocabTile(const LocalTensor<T>& ub, int64_t rowBase, int64_t vOff, int64_t aRows,
                                           int64_t vCur);
    __aicore__ inline void ComputeSoftmaxTile(const LocalTensor<T>& vocabUb, const LocalTensor<float>& outUb,
                                              const LocalTensor<float>& maxUb, const LocalTensor<float>& sumScaleUb,
                                              int64_t aRows, int64_t vCur);
    __aicore__ inline void CopyOutSoftmaxTile(const LocalTensor<float>& ub, int64_t rowBase, int64_t vOff,
                                              int64_t aRows, int64_t vCur);
    __aicore__ inline void RestoreSoftmaxScale(AscendC::Reg::RegTensor<float>& value,
                                               AscendC::Reg::RegTensor<float>& scale,
                                               AscendC::Reg::RegTensor<float>& quotient,
                                               AscendC::Reg::RegTensor<float>& denominator,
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

    static_assert(2 * A_PER_LOOP <= VL_FP32, "Sum and scale must fit in the scalar buffer");
    static constexpr uint32_t BLOCK_FP32 = UB_BLOCK_SIZE / sizeof(float);
    static_assert(A_PER_LOOP * BLOCK_FP32 <= VL_FP32, "Broadcast sums must fit in the scalar buffer");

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
    // Packed row vectors: scaled denominator and its power-of-two scale.
    TBuf<> sumScaleBuf_;
    TBuf<> softmaxTmpBuf_;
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
        pipe_->InitBuffer(sumScaleBuf_, SCALAR_BUF_BYTES);
        pipe_->InitBuffer(softmaxTmpBuf_, 3 * SCALAR_BUF_BYTES);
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

    // 2. Compute loss and the scaled denominators used by softmax.
    // Each V partition needs the metadata; only partition zero writes loss.
    LocalTensor<float> sumScaleUb = sumScaleBuf_.Get<float>();
    LocalTensor<float> lossUb = lossScalarQue_.AllocTensor<float>();
    ComputeLossAndScale(sumUb, predUb, lossUb, sumScaleUb, aRows);
    lossScalarQue_.EnQue(lossUb);
    lossUb = lossScalarQue_.DeQue<float>();
    if (vPartIdx_ == 0) {
        DataCopyExtParams lossCopyParams{1, static_cast<uint32_t>(aRows * sizeof(float)), 0, 0, 0};
        DataCopyPad(lossGm_[rowBase], lossUb, lossCopyParams);
    }
    lossScalarQue_.FreeTensor(lossUb);

    // 3. Compute softmax for this V partition using SimpleSoftMax.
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
        ComputeSoftmaxTile(vocabUb, outUb, maxUb, sumScaleUb, aRows, vCur);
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
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeLossAndScale(
    const LocalTensor<float>& sumExpUb, const LocalTensor<float>& predictedUb, const LocalTensor<float>& lossUb,
    const LocalTensor<float>& sumScaleUb, int64_t aRows)
{
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumExpUb.GetPhyAddr();
    __ubuf__ float* predAddr = (__ubuf__ float*)predictedUb.GetPhyAddr();
    __ubuf__ float* lossAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    __ubuf__ float* sumScaleAddr = (__ubuf__ float*)sumScaleUb.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t count = static_cast<uint32_t>(aRows);
        AscendC::Reg::RegTensor<float> sumReg, predReg, logReg, oneReg;
        AscendC::Reg::RegTensor<float> absSumReg, boundLow, boundHigh, scaleUp, scaleDown, scaleReg, scaledSum;
        AscendC::Reg::MaskReg lowMask, highMask;
        AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::DataCopy(sumReg, sumAddr);
        AscendC::Reg::DataCopy(predReg, predAddr);
        AscendC::Reg::Log<float, &castLogFt32False>(logReg, sumReg, pMask);
        AscendC::Reg::Sub(logReg, logReg, predReg, pMask);
        AscendC::Reg::DataCopy(lossAddr, logReg, pMask);
        AscendC::Reg::Duplicate(oneReg, 1.0f, pMask);
        // Normalize by exact powers of two before division.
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

        AscendC::Reg::DataCopy(sumScaleAddr, scaledSum, pMask);
        AscendC::Reg::DataCopy(sumScaleAddr + A_PER_LOOP, scaleReg, pMask);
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
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(aRows);
    copyParams.blockLen = static_cast<uint32_t>(blockLen);
    copyParams.srcStride = (tl_->vLen - vCur) * static_cast<int64_t>(sizeof(T));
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
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::RestoreSoftmaxScale(
    AscendC::Reg::RegTensor<float>& value, AscendC::Reg::RegTensor<float>& scale,
    AscendC::Reg::RegTensor<float>& quotient, AscendC::Reg::RegTensor<float>& denominator, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> bound, zero, one, factor, fallback;
    AscendC::Reg::RegTensor<float> n, r, residual, temp, polynomial, rSquared, high, low, q, correction;
    AscendC::Reg::RegTensor<int32_t> exponent;
    AscendC::Reg::MaskReg positive, large, active, ordered;
    AscendC::Reg::Duplicate(zero, 0.0f, mask);
    AscendC::Reg::Duplicate(one, 1.0f, mask);
    AscendC::Reg::Duplicate(bound, 80.0f, mask);
    AscendC::Reg::Compare<float, CMPMODE::GT>(positive, value, zero, mask);
    AscendC::Reg::Abs(temp, value, mask);
    AscendC::Reg::Compare<float, CMPMODE::GT>(large, temp, bound, mask);
    AscendC::Reg::Compare<float, CMPMODE::LE>(active, value, bound, mask);
    AscendC::Reg::And(active, active, positive, mask);
    // Restore the SDK result, retaining the split exponential for large-magnitude arguments.
    AscendC::Reg::Muls(temp, value, 0.25f, mask);
    AscendC::Reg::Muls(r, value, 0.5f, mask);
    AscendC::Reg::Select(temp, r, temp, positive);
    AscendC::Reg::Exp(factor, temp, mask);
    AscendC::Reg::Select(factor, factor, one, large);
    AscendC::Reg::Mul(fallback, quotient, scale, mask);
    AscendC::Reg::Mul(fallback, fallback, factor, mask);
    AscendC::Reg::Select(factor, one, factor, positive);
    AscendC::Reg::Mul(fallback, fallback, factor, mask);
    AscendC::Reg::Mul(fallback, fallback, factor, mask);

    // For 0 < delta <= 80, reduce delta = n*ln(2) + r, |r| < 0.347 (including FP32 range-reduction rounding).
    // The leading ln(2) part has enough trailing zero bits for an exact n product.
    AscendC::Reg::Select(r, value, zero, active);
    AscendC::Reg::Muls(n, r, 0x1.715476p0f, mask); // 1/ln(2)
    AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(n, n, mask);
    AscendC::Reg::Duplicate(temp, -0.693145751953125f, mask);
    AscendC::Reg::MulAddDst(r, n, temp, mask);
    AscendC::Reg::Muls(residual, n, -1.428606765330187e-6f, mask); // remaining ln(2)
    AscendC::Reg::Add(temp, r, residual, mask);
    AscendC::Reg::Sub(r, r, temp, mask);
    AscendC::Reg::Add(residual, r, residual, mask);
    r = temp;
    // exp(r) = 1 + r + r*r*(1/2! + r/3! + ... + r^6/8!).
    // Degree 8 has a truncation error below 3e-10 on this reduced interval.
    AscendC::Reg::Duplicate(polynomial, 1.0f / 40320.0f, mask);
    AscendC::Reg::Duplicate(temp, 1.0f / 5040.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Duplicate(temp, 1.0f / 720.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Duplicate(temp, 1.0f / 120.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Duplicate(temp, 1.0f / 24.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Duplicate(temp, 1.0f / 6.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Duplicate(temp, 1.0f / 2.0f, mask);
    AscendC::Reg::MulAddDst(temp, polynomial, r, mask);
    polynomial = temp;
    AscendC::Reg::Add(high, one, r, mask);
    AscendC::Reg::Sub(low, one, high, mask);
    AscendC::Reg::Add(low, low, r, mask);
    AscendC::Reg::Mul(rSquared, r, r, mask);
    AscendC::Reg::MulAddDst(low, rSquared, polynomial, mask);
    AscendC::Reg::Add(temp, high, low, mask);
    AscendC::Reg::MulAddDst(low, residual, temp, mask);
    // Normalize the pair so the division correction remains small.
    AscendC::Reg::Add(temp, high, low, mask);
    AscendC::Reg::Sub(high, high, temp, mask);
    AscendC::Reg::Add(low, low, high, mask);
    high = temp;
    // FMA retains the division residual; apply it before the final FP32 rounding.
    AscendC::Reg::Div(q, high, denominator, mask);
    AscendC::Reg::Muls(temp, q, -1.0f, mask);
    correction = high;
    AscendC::Reg::MulAddDst(correction, temp, denominator, mask);
    AscendC::Reg::Add(correction, correction, low, mask);
    AscendC::Reg::Div(correction, correction, denominator, mask);
    AscendC::Reg::Add(q, q, correction, mask);
    AscendC::Reg::Cast<int32_t, float, exponentIntCast>(exponent, n, mask);
    AscendC::Reg::Adds(exponent, exponent, 127, mask);
    AscendC::Reg::ShiftLefts(exponent, exponent, static_cast<int16_t>(23), mask);
    factor.reg[0] = (vector_f32)exponent.reg[0];
    AscendC::Reg::Mul(q, q, factor, mask);
    AscendC::Reg::Mul(q, q, scale, mask);
    // Zero/infinite denominators retain the SDK's IEEE result.
    AscendC::Reg::Compare<float, CMPMODE::EQ>(ordered, q, q, mask);
    AscendC::Reg::And(active, active, ordered, mask);
    AscendC::Reg::Select(value, q, fallback, active);
}

template <typename T, bool fullPath>
__aicore__ inline void FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>::ComputeSoftmaxTile(
    const LocalTensor<T>& vocabUb, const LocalTensor<float>& outUb, const LocalTensor<float>& maxUb,
    const LocalTensor<float>& sumScaleUb, int64_t aRows, int64_t vCur)
{
    __ubuf__ T* vocabAddr = (__ubuf__ T*)vocabUb.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outUb.GetPhyAddr();
    __ubuf__ float* maxAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    __ubuf__ float* sumScaleAddr = (__ubuf__ float*)sumScaleUb.GetPhyAddr();
    uint16_t aRowsU16 = static_cast<uint16_t>(aRows);
    uint16_t totalLoops = static_cast<uint16_t>(ops::CeilDiv(vCur, static_cast<int64_t>(VL_FP32)));
    uint32_t rowStride = static_cast<uint32_t>(tl_->vPerLoop);
    // Keep the positive half split; quarter negative exponents to avoid premature underflow.
    AscendC::Duplicate(outUb, 0.0f, static_cast<uint32_t>(aRows * rowStride));
    AscendC::PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> m, x, delta, splitDelta, quarterDelta, absDelta, bound, negativeBound;
        AscendC::Reg::Duplicate(bound, 80.0f);
        AscendC::Reg::Duplicate(negativeBound, -80.0f);
        for (uint16_t j = 0; j < aRowsU16; ++j) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(m, maxAddr + j);
            uint32_t count = static_cast<uint32_t>(vCur);
            for (uint16_t i = 0; i < totalLoops; ++i) {
                auto mask = AscendC::Reg::UpdateMask<float>(count);
                uint32_t offset = j * rowStride + i * VL_FP32;
                LoadVocabToFp32(vocabAddr, x, mask, offset);
                AscendC::Reg::Sub(delta, x, m, mask);
                AscendC::Reg::MaskReg large, negativeLarge;
                AscendC::Reg::Abs(absDelta, delta, mask);
                AscendC::Reg::Compare<float, CMPMODE::GT>(large, absDelta, bound, mask);
                AscendC::Reg::Muls(splitDelta, delta, 0.5f, mask);
                AscendC::Reg::Muls(quarterDelta, delta, 0.25f, mask);
                AscendC::Reg::Compare<float, CMPMODE::LT>(negativeLarge, delta, negativeBound, mask);
                AscendC::Reg::Select(splitDelta, quarterDelta, splitDelta, negativeLarge);
                AscendC::Reg::Select(delta, splitDelta, delta, large);
                AscendC::Reg::DataCopy(outAddr + offset, delta, mask);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    auto packedSum = softmaxTmpBuf_.Get<float>();
    auto packedMax = packedSum[VL_FP32];
    auto scratch = softmaxTmpBuf_.Get<uint8_t>()[2 * SCALAR_BUF_BYTES];
    __ubuf__ float* sumAddr = (__ubuf__ float*)packedSum.GetPhyAddr();
    __ubuf__ float* zeroAddr = (__ubuf__ float*)packedMax.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> sum, zero;
        auto all = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::Duplicate(zero, 0.0f, all);
        AscendC::Reg::DataCopy(zeroAddr, zero, all);
        for (uint16_t j = 0; j < aRowsU16; ++j) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum, sumScaleAddr + j);
            uint32_t count = BLOCK_FP32;
            auto mask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::DataCopy(sumAddr + j * BLOCK_FP32, sum, mask);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    uint32_t alignedK = static_cast<uint32_t>(ops::CeilDiv(vCur, static_cast<int64_t>(BLOCK_FP32)) * BLOCK_FP32);
    SoftMaxTiling sdkTiling{};
    sdkTiling.srcM = 1;
    sdkTiling.srcK = alignedK;
    SoftMaxShapeInfo sdkShape{1, alignedK, 1, static_cast<uint32_t>(vCur)};
    for (uint16_t j = 0; j < aRowsU16; ++j) {
        auto row = outUb[j * rowStride];
        AscendC::SimpleSoftMax<float>(row, packedSum[j * BLOCK_FP32], packedMax, row, scratch, sdkTiling, sdkShape);
    }
    AscendC::PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> maxReg, xReg, yReg, scaleReg, quotientReg, sumReg;
        for (uint16_t j = 0; j < aRowsU16; j++) {
            // Broadcast the maximum and scaled division metadata for this row.
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, sumScaleAddr + j);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, maxAddr + j);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scaleReg,
                                                                                sumScaleAddr + A_PER_LOOP + j);
            uint32_t count = static_cast<uint32_t>(vCur);
            for (uint16_t i = 0; i < totalLoops; ++i) {
                auto mask = AscendC::Reg::UpdateMask<float>(count);
                uint32_t offset = j * rowStride + i * VL_FP32;
                LoadVocabToFp32(vocabAddr, xReg, mask, offset);
                AscendC::Reg::Sub(yReg, xReg, maxReg, mask);
                AscendC::Reg::DataCopy(quotientReg, outAddr + offset);
                RestoreSoftmaxScale(yReg, scaleReg, quotientReg, sumReg, mask);
                AscendC::Reg::DataCopy(outAddr + offset, yReg, mask);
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
    DataCopyExtParams copyParams;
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
            AscendC::Reg::Log<float, &castLogFt32False>(logReg, sumReg, fullMask);
            AscendC::Reg::Sub(logReg, logReg, predReg, fullMask);
            AscendC::Reg::DataCopy(lossAddr + offset, logReg, fullMask);
            offset += VL_FP32;
        }
        for (uint16_t i = fullLoops; i < totalLoops; i++) {
            uint32_t tail = tailCount;
            AscendC::Reg::MaskReg tailMask = AscendC::Reg::UpdateMask<float>(tail);
            AscendC::Reg::DataCopy(sumReg, sumAddr + offset);
            AscendC::Reg::DataCopy(predReg, predAddr + offset);
            AscendC::Reg::Log<float, &castLogFt32False>(logReg, sumReg, tailMask);
            AscendC::Reg::Sub(logReg, logReg, predReg, tailMask);
            AscendC::Reg::DataCopy(lossAddr + offset, logReg, tailMask);
        }
    }
}

} // namespace FusedCrossEntropyLossWithMaxSumOps
#endif // FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_AR_H
