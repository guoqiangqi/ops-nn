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
 * \file confusion_softmax_grad_ar_full_load.h
 * \brief
 */

#ifndef NORM_CONFUSION_SOFTMAX_GRAD_AR_FULL_LOAD_H
#define NORM_CONFUSION_SOFTMAX_GRAD_AR_FULL_LOAD_H

#include "confusion_softmax_grad_base.h"
#include "vf/confusion_softmax_grad_vf.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace ConfusionSoftmaxGradOps {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;

constexpr static uint32_t DOUBLE_BUFFER = 2;
constexpr static uint32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <typename T>
class ConfusionSoftmaxGradAR : public ConfusionSoftmaxGradOpsBase {
public:
    __aicore__ inline ConfusionSoftmaxGradAR(TPipe* pipe) { pipe_ = pipe; };

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y, const SoftmaxGradARTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessUB(int64_t ubA, int64_t aOffset);

    __aicore__ inline void NormCompute(const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor,
                                       const LocalTensor<T>& x1Tensor, const LocalTensor<float>& reduceSumTempTensor,
                                       const int64_t aSize, const int64_t rSize, const int64_t stride);
    __aicore__ inline void NormComputePost(const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor,
                                           const LocalTensor<T>& x1Tensor,
                                           const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                           const int64_t rSize, const int64_t stride);

    __aicore__ inline void NormComputePostWithMul(const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor,
                                                  const LocalTensor<T>& x1Tensor, const int64_t aSize,
                                                  const int64_t rSize, const int64_t stride);

    __aicore__ inline void CopyInX(const LocalTensor<T>& xInUb, const GlobalTensor<T>& xInGm, int64_t ubA,
                                   int64_t offset);
    __aicore__ inline void CopyOutY(const LocalTensor<T>& yOutUb, int64_t ubA, int64_t offset);

private:
    /* global memory address */
    GlobalTensor<T> xGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> gradQueue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;

    TBuf<> binaryAddLocalBuffer_;

    int64_t blockA_ = 0; // 获取分块操作中的单个块的大小
    const SoftmaxGradARTilingData* tl_ = nullptr;
};

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y,
                                                       const SoftmaxGradARTilingData* tilingData)
{
    this->tl_ = tilingData;
    // 获取分块操作中的单个块的大小。判断是否是最后一块，是最后一块，则等于剩余元素的数量，否则等于固定的单核处理的行数
    this->blockA_ = (AscendC::GetBlockIdx() == AscendC::GetBlockNum() - 1) ?
                        (tl_->a - tl_->aBlockFactor * (AscendC::GetBlockNum() - 1)) :
                        tl_->aBlockFactor;

    // 初始化GM Tensor
    int64_t aGmOffset = tl_->aBlockFactor * AscendC::GetBlockIdx() * tl_->r;
    xGm_.SetGlobalBuffer((__gm__ T*)x + aGmOffset);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad + aGmOffset);
    yGm_.SetGlobalBuffer((__gm__ T*)y + aGmOffset);

    // 初始化Pipe
    int64_t ubBufferSize = tl_->ubFactor * tl_->rAligned;
    pipe_->InitBuffer(this->xQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));
    pipe_->InitBuffer(this->gradQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));
    pipe_->InitBuffer(this->yQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));

    pipe_->InitBuffer(this->binaryAddLocalBuffer_, static_cast<uint32_t>(tl_->binaryTmpSize));
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::Process()
{
    // ubLoop: 表示需要多少个子块来覆盖singleA大小的数据
    int64_t ubLoop = ops::CeilDiv(this->blockA_, tl_->ubFactor);
    int64_t lastUbFactor = this->blockA_ - tl_->ubFactor * (ubLoop - 1);
    // 循环处理每个子块
    for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoop; ubLoopIdx++) {
        // aOffset：计算当前子块的偏移量
        int64_t aOffset = ubLoopIdx * tl_->ubFactor * tl_->r;
        int64_t ubA = (ubLoopIdx == (ubLoop - 1)) ? lastUbFactor : tl_->ubFactor;
        ProcessUB(ubA, aOffset);
    }
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::ProcessUB(int64_t ubA, int64_t aOffset)
{
    LocalTensor<T> gradInUb = gradQueue_.AllocTensor<T>();
    CopyInX(gradInUb, gradGm_, ubA, aOffset);
    gradQueue_.EnQue(gradInUb);

    LocalTensor<T> xInUb = xQueue_.AllocTensor<T>();
    CopyInX(xInUb, xGm_, ubA, aOffset);
    xQueue_.EnQue(xInUb);

    xInUb = xQueue_.DeQue<T>();
    gradInUb = gradQueue_.DeQue<T>();

    LocalTensor<float> binaryAddLocalTensor = binaryAddLocalBuffer_.AllocTensor<float>();

    LocalTensor<T> yInUb = yQueue_.AllocTensor<T>();
    NormCompute(yInUb, gradInUb, xInUb, binaryAddLocalTensor, ubA, tl_->r, tl_->rAligned);
    yQueue_.EnQue(yInUb);
    xQueue_.FreeTensor<T>(xInUb);
    gradQueue_.FreeTensor<T>(gradInUb);

    LocalTensor<T> yOutUb = yQueue_.DeQue<T>();
    CopyOutY(yOutUb, ubA, aOffset);
    yQueue_.FreeTensor(yOutUb);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::NormComputePostWithMul(const LocalTensor<T>& dstTensor,
                                                                         const LocalTensor<T>& x0Tensor,
                                                                         const LocalTensor<T>& x1Tensor,
                                                                         const int64_t aSize, const int64_t rSize,
                                                                         const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize > CONST_TWO * VL_FP32) {
        return;
    }

    uint16_t loopTimes = aSize;

    if (rSize <= VL_FP32) {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();

        asc_vf_call<ArFullLoadPostWithMulSmallVF<T>>(dst, x0, x1, loopTimes, stride, rSize);
    } else {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x0_1 = (__ubuf__ T*)x0Tensor.GetPhyAddr() + VL_FP32;

        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();
        __ubuf__ T* x1_1 = (__ubuf__ T*)x1Tensor.GetPhyAddr() + VL_FP32;

        asc_vf_call<ArFullLoadPostWithMulLargeVF<T>>(dst, x0, x0_1, x1, x1_1, loopTimes, stride, rSize);
    }
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::NormCompute(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor, const LocalTensor<T>& x1Tensor,
    const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VL_FP32) {
        NormComputePostWithMul(dstTensor, x0Tensor, x1Tensor, aSize, rSize, stride);
        return;
    }

    int64_t ceilVLCount = ops::CeilDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                       static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t floorVLCount = ops::FloorDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                         static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = aSize;
    uint16_t tailFoldLoopTimes = ceilVLCount - floorVLCount;
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VL_FP32);
    uint16_t mainFoldLoopTimes = floorVLCount - foldPoint;
    uint16_t unFoldLoopTimes = foldPoint + foldPoint - ceilVLCount;
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL_FP32;
    uint32_t outerLoopDstStride = ops::Aligned(static_cast<int64_t>(foldPoint),
                                               static_cast<int64_t>(Ops::Base::GetUbBlockSize() / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VL_FP32;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_FP32;
    int64_t tailSrcBOffset = floorVLCount * VL_FP32;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_FP32;

    __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();

    __ubuf__ T* foldSrcX0A = (__ubuf__ T*)x0Tensor.GetPhyAddr();
    __ubuf__ T* foldSrcX0B = (__ubuf__ T*)x0Tensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ T* tailSrcX0A = (__ubuf__ T*)x0Tensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ T* tailSrcX0B = (__ubuf__ T*)x0Tensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ T* unFoldX0 = (__ubuf__ T*)x0Tensor.GetPhyAddr() + unFoldSrcOffset;

    __ubuf__ T* foldSrcX1A = (__ubuf__ T*)x1Tensor.GetPhyAddr();
    __ubuf__ T* foldSrcX1B = (__ubuf__ T*)x1Tensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ T* tailSrcX1A = (__ubuf__ T*)x1Tensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ T* tailSrcX1B = (__ubuf__ T*)x1Tensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ T* unFoldX1 = (__ubuf__ T*)x1Tensor.GetPhyAddr() + unFoldSrcOffset;

    ArFullLoadNormComputeAddr<T> addr;
    addr.sumBase = dst;
    addr.foldSrcX0A = foldSrcX0A;
    addr.foldSrcX0B = foldSrcX0B;
    addr.tailSrcX0A = tailSrcX0A;
    addr.tailSrcX0B = tailSrcX0B;
    addr.unFoldX0 = unFoldX0;
    addr.foldSrcX1A = foldSrcX1A;
    addr.foldSrcX1B = foldSrcX1B;
    addr.tailSrcX1A = tailSrcX1A;
    addr.tailSrcX1B = tailSrcX1B;
    addr.unFoldX1 = unFoldX1;
    ArFullLoadNormComputeShape shape;
    shape.outerLoopTimes = outerLoopTimes;
    shape.tailFoldLoopTimes = tailFoldLoopTimes;
    shape.tailFoldElemCount = tailFoldElemCount;
    shape.mainFoldLoopTimes = mainFoldLoopTimes;
    shape.unFoldLoopTimes = unFoldLoopTimes;
    shape.outerLoopStride = outerLoopStride;
    shape.innerLoopStride = innerLoopStride;
    shape.outerLoopDstStride = outerLoopDstStride;
    asc_vf_call<ArFullLoadNormComputeVF<T>>(addr, shape);
    NormComputePost(dstTensor, x0Tensor, x1Tensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::NormComputePost(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor, const LocalTensor<T>& x1Tensor,
    const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize > CONST_TWO * VL_FP32) {
        return;
    }

    uint16_t loopTimes = aSize;
    uint16_t rLoopCount = tl_->rLoopCount;
    uint16_t oriR = tl_->r;
    uint16_t oriRAligned = tl_->rAligned;

    if (rSize <= VL_FP32) {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();
        __ubuf__ float* sumTmp = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();

        asc_vf_call<ArFullLoadPostSmallVF<T>>(dst, x0, x1, sumTmp, loopTimes, stride, rSize, rLoopCount, oriR,
                                              oriRAligned);
    } else {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ float* sumTmpA = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
        __ubuf__ float* sumTmpB = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr() + VL_FP32;
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();

        asc_vf_call<ArFullLoadPostLargeVF<T>>(dst, x0, sumTmpA, sumTmpB, loopTimes, stride, rSize, rLoopCount, oriR,
                                              oriRAligned);
    }
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::CopyInX(const LocalTensor<T>& xInUb, const GlobalTensor<T>& xInGm,
                                                          int64_t ubA, int64_t offset)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = ubA;
    copyInParams.blockLen = tl_->r * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (tl_->rAligned - tl_->r) * sizeof(T) / BLOCK_SIZE;
    DataCopyPad(xInUb, xInGm[offset], copyInParams, padParams);
}

template <typename T>
__aicore__ inline void ConfusionSoftmaxGradAR<T>::CopyOutY(const LocalTensor<T>& yOutUb, int64_t ubA, int64_t offset)
{
    DataCopyExtParams copyOutParams;
    copyOutParams.blockCount = ubA;
    copyOutParams.blockLen = tl_->r * sizeof(T);
    copyOutParams.srcStride = (tl_->rAligned - tl_->r) * sizeof(T) / BLOCK_SIZE;
    copyOutParams.dstStride = 0;
    DataCopyPad(yGm_[offset], yOutUb, copyOutParams);
}

} // namespace ConfusionSoftmaxGradOps

#endif // NORM_CONFUSION_SOFTMAX_GRAD_AR_FULL_LOAD_H
