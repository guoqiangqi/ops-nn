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
 * \file confusion_softmax_grad_ar_recompute.h
 * \brief
 */

#ifndef NORM_CONFUSION_SOFTMAX_GRAD_AR_RECOMPUTE_H
#define NORM_CONFUSION_SOFTMAX_GRAD_AR_RECOMPUTE_H

#include "confusion_softmax_grad_base.h"
#include "vf/confusion_softmax_grad_vf.h"

namespace ConfusionSoftmaxGradOps {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::StoreAlign;

constexpr int64_t AR_RECOMPUTE_SUM_BUFFER_BTYES = Ops::Base::GetUbBlockSize();
constexpr int64_t AR_RECOMPUTE_SUM_LEN = AR_RECOMPUTE_SUM_BUFFER_BTYES / sizeof(float);
constexpr int64_t AR_RECOMPUTE_CACHE_SLOT_NUM = 64; // UB间二分累加Cache最大数量
constexpr int64_t AR_RECOMPUTE_BINARY_CACHE_BTYES = AR_RECOMPUTE_CACHE_SLOT_NUM * Ops::Base::GetUbBlockSize();
constexpr static float CONST_FP32_MIN = -(__builtin_inff());
constexpr int64_t A_IN_IN = 1;

template <typename T>
class ConfusionSoftmaxGradArRecompute : public ConfusionSoftmaxGradOpsBase {
public:
    __aicore__ inline ConfusionSoftmaxGradArRecompute(TPipe* pipe) { pipe_ = pipe; };
    __aicore__ inline void Init(GM_ADDR x0, GM_ADDR x1, GM_ADDR y, const SoftmaxGradARRecomputeTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalcReduceSum(int64_t xDimOffset);
    __aicore__ inline void CalcOutVF(uint32_t ubFactor);
    __aicore__ inline void MainBlockVF(__ubuf__ float* dst, uint32_t ubFactor);
    __aicore__ inline void FoldBlockVF(__ubuf__ float* dst, uint32_t ubFactor);

    __aicore__ inline void CopyInX0(int64_t xGmOffset, uint32_t ubFactor);
    __aicore__ inline void CopyInX0X1(int64_t xGmOffset, uint32_t ubFactor);
    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t ubFactor);

protected:
    GlobalTensor<T> x0Gm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> yGm_;

    const SoftmaxGradARRecomputeTilingData* tl_ = nullptr;
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> x0Queue_;
    TQue<QuePosition::VECIN, 1> x1Queue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;

    TBuf<> xSumBuffer_;
    TBuf<> cachebuffer_;

    uint32_t blockIdx_ = GetBlockIdx();
    uint64_t currentRowBlock_ = 0;
    uint32_t resultCacheID_ = 0;

    LocalTensor<float> xSumTensor_;
};

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::Init(GM_ADDR x0, GM_ADDR x1, GM_ADDR y,
                                                                const SoftmaxGradARRecomputeTilingData* tilingData)
{
    tl_ = tilingData;

    int64_t rowBlockCount = ops::FloorDiv(tl_->a, tl_->aBlockFactor);
    int64_t tailBlockFactor = tl_->a - rowBlockCount * tl_->aBlockFactor;

    if (blockIdx_ < rowBlockCount) {
        currentRowBlock_ = tl_->aBlockFactor;
    } else {
        currentRowBlock_ = tailBlockFactor;
    }

    if (tl_->basicBlockLoop == 0) {
        resultCacheID_ = 0;
    } else {
        resultCacheID_ = GetCacheID(tl_->basicBlockLoop - 1);
    }

    x0Gm_.SetGlobalBuffer((__gm__ T*)x0);
    x1Gm_.SetGlobalBuffer((__gm__ T*)x1);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_->InitBuffer(x0Queue_, DOUBLE_BUFFER, tl_->ubFactor * sizeof(T));
    pipe_->InitBuffer(x1Queue_, DOUBLE_BUFFER, tl_->ubFactor * sizeof(T));
    pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, tl_->ubFactor * sizeof(float));

    pipe_->InitBuffer(xSumBuffer_, AR_RECOMPUTE_SUM_BUFFER_BTYES);
    pipe_->InitBuffer(cachebuffer_, AR_RECOMPUTE_BINARY_CACHE_BTYES);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::Process()
{
    int64_t xDimOffsetPerCore = tl_->aBlockFactor * blockIdx_; // 每个核按行的偏移

    for (uint64_t rowIdx = 0; rowIdx < currentRowBlock_; rowIdx++) {
        int64_t xDimOffset = (xDimOffsetPerCore + rowIdx) * tl_->r; // 每行的偏移量

        CalcReduceSum(xDimOffset);

        for (uint64_t ubIdx = 0; ubIdx < tl_->aLoopCountCeil; ubIdx++) {
            int64_t xUbOffset = xDimOffset + tl_->ubFactor * ubIdx;
            int64_t ubFactor = tl_->ubFactor;
            if (ubIdx == tl_->aLoopCountCeil - 1 && tl_->ubFactorTail > 0) {
                ubFactor = tl_->ubFactorTail;
            }

            CopyInX0(xUbOffset, ubFactor);
            CalcOutVF(ubFactor);
            CopyOutY(xUbOffset, ubFactor);
        }
    }
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::CalcReduceSum(int64_t xDimOffset)
{
    LocalTensor<float> cacheLocal = cachebuffer_.Get<float>();
    LocalTensor<float> xSum = xSumBuffer_.Get<float>();

    LocalTensor<float> xTmp = yQueue_.AllocTensor<float>();
    __ubuf__ float* xTmpLocal = (__ubuf__ float*)xTmp.GetPhyAddr();

    // ub间累加fold折叠到main
    for (uint64_t basicBlockIdx = 0; basicBlockIdx < tl_->basicBlockLoop; basicBlockIdx++) {
        int64_t xMainOffset = xDimOffset + tl_->ubFactor * basicBlockIdx;
        int64_t xFoldOffset = xDimOffset + tl_->ubFactor * (tl_->basicBlockLoop + basicBlockIdx);

        CopyInX0X1(xMainOffset, tl_->ubFactor);
        MainBlockVF(xTmpLocal, tl_->ubFactor);

        if (basicBlockIdx < tl_->mainFoldCount) {
            CopyInX0X1(xFoldOffset, tl_->ubFactor);
            FoldBlockVF(xTmpLocal, tl_->ubFactor);
        } else if ((basicBlockIdx == tl_->mainFoldCount) && (tl_->ubFactorTail > 0)) {
            CopyInX0X1(xFoldOffset, tl_->ubFactorTail);
            FoldBlockVF(xTmpLocal, tl_->ubFactorTail);
        }

        // 计算UB内二分累加
        int64_t cacheId = GetCacheID(basicBlockIdx);
        uint32_t srcShape[2] = {uint32_t(A_IN_IN), uint32_t(tl_->ubFactor)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(xSum, xTmp, srcShape, false);
        UpdateCache(cacheLocal, xSum, cacheId, A_IN_IN * AR_RECOMPUTE_SUM_LEN, A_IN_IN);
    }

    // R很小，不需要做UB间二分累加
    if (tl_->basicBlockLoop == 0) {
        CopyInX0X1(xDimOffset, tl_->ubFactor);
        MainBlockVF(xTmpLocal, tl_->ubFactor);
        uint32_t srcShape[2] = {uint32_t(A_IN_IN), uint32_t(tl_->ubFactor)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(xSum, xTmp, srcShape, false);
    }

    yQueue_.FreeTensor(xTmp);

    xSumTensor_ = tl_->basicBlockLoop > 0 ? cacheLocal[resultCacheID_ * AR_RECOMPUTE_SUM_LEN] : xSum;
}

// cast + mul
template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::MainBlockVF(__ubuf__ float* dst, uint32_t ubFactor)
{
    LocalTensor<T> x0 = x0Queue_.DeQue<T>();
    LocalTensor<T> x1 = x1Queue_.DeQue<T>();

    __ubuf__ T* x0Local = (__ubuf__ T*)x0.GetPhyAddr();
    __ubuf__ T* x1Local = (__ubuf__ T*)x1.GetPhyAddr();

    asc_vf_call<ArRecomputeMainBlockComputeVF<T>>(dst, x0Local, x1Local, ubFactor);

    x0Queue_.FreeTensor(x0);
    x1Queue_.FreeTensor(x1);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::FoldBlockVF(__ubuf__ float* dst, uint32_t ubFactor)
{
    LocalTensor<T> x0 = x0Queue_.DeQue<T>();
    LocalTensor<T> x1 = x1Queue_.DeQue<T>();

    __ubuf__ T* x0Local = (__ubuf__ T*)x0.GetPhyAddr();
    __ubuf__ T* x1Local = (__ubuf__ T*)x1.GetPhyAddr();

    asc_vf_call<ArRecomputeFoldBlockComputeVF<T>>(dst, x0Local, x1Local, ubFactor);

    x0Queue_.FreeTensor(x0);
    x1Queue_.FreeTensor(x1);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::CalcOutVF(uint32_t ubFactor)
{
    LocalTensor<T> x0 = x0Queue_.DeQue<T>();
    LocalTensor<T> y = yQueue_.AllocTensor<T>();

    __ubuf__ float* xSumLocal = (__ubuf__ float*)xSumTensor_.GetPhyAddr();
    __ubuf__ T* x0Local = (__ubuf__ T*)x0.GetPhyAddr();
    __ubuf__ T* yLocal = (__ubuf__ T*)y.GetPhyAddr();

    asc_vf_call<ArRecomputeCalcOutComputeVF<T>>(xSumLocal, x0Local, yLocal, ubFactor);

    yQueue_.EnQue(y);
    x0Queue_.FreeTensor(x0);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::CopyOutY(int64_t yGmOffset, int64_t ubFactor)
{
    LocalTensor<T> y = yQueue_.DeQue<T>();
    DataCopyExtParams copyOutParams;
    copyOutParams.blockCount = 1;
    copyOutParams.blockLen = ubFactor * sizeof(T);
    copyOutParams.srcStride = 0;
    copyOutParams.dstStride = 0;
    DataCopyPad<T, PaddingMode::Normal>(yGm_[yGmOffset], y, copyOutParams);
    yQueue_.FreeTensor(y);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::CopyInX0X1(int64_t xGmOffset, uint32_t ubFactor)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = ubFactor * sizeof(T);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;

    LocalTensor<T> x0 = x0Queue_.AllocTensor<T>();
    DataCopyPad(x0, x0Gm_[xGmOffset], params, padParams);
    x0Queue_.EnQue(x0);

    LocalTensor<T> x1 = x1Queue_.AllocTensor<T>();
    DataCopyPad(x1, x1Gm_[xGmOffset], params, padParams);
    x1Queue_.EnQue(x1);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradArRecompute<T>::CopyInX0(int64_t xGmOffset, uint32_t ubFactor)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = ubFactor * sizeof(T);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;

    LocalTensor<T> x0 = x0Queue_.AllocTensor<T>();
    DataCopyPad(x0, x0Gm_[xGmOffset], params, padParams);
    x0Queue_.EnQue(x0);
}

} // namespace ConfusionSoftmaxGradOps

#endif // NORM_CONFUSION_SOFTMAX_GRAD_AR_RECOMPUTE_H
