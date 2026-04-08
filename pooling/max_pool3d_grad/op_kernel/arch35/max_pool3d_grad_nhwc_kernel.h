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
 * \file max_pool3d_grad_nhwc_kernel.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool3d_grad_small_kernel_gather.h"
#include "max_pool3d_grad_struct.h"

namespace MaxPool3DGradNDHWCKernelNameSpace
{
using namespace AscendC;
using namespace MaxPool3DSmallKernelNameSpace;

constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t HELPER_BUFFER_SIZE = platform::GetVRegSize() * 5;
constexpr int64_t HELPER_BUFFER_SIZE_512 = 512;
constexpr int64_t THREE_DIM = 3;
constexpr int64_t DIGIT_1 = 1;
constexpr int64_t DIGIT_2 = 2;

template <typename T1, typename T2, uint32_t IS_PAD = 0>
class MaxPool3DGradNDHWCKernel
{
public:
    __aicore__ inline MaxPool3DGradNDHWCKernel(
        TPipe* pipe, const Pool3DGradNameSpace::Pool3DGradNDHWCTilingData* __restrict tiling)
        : pipe_(pipe), tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void ParseTilingData();
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void FillPadNegVF(__local_mem__ T1* xLocalAddr);
    __aicore__ inline void CopyOut();

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> maxValueQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;
    TBuf<TPosition::VECCALC> helperTBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> yGm_;
    GlobalTensor<T2> argmaxGm_;

    const Pool3DGradNameSpace::Pool3DGradNDHWCTilingData* tilingData_;
    uint32_t blockIdx_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(T1) >= BLOCK_SIZE / sizeof(T2) ? BLOCK_SIZE / sizeof(T1) : BLOCK_SIZE / sizeof(T2);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T2 = platform::GetVRegSize() / sizeof(T2);

    // 输出域大小
    int64_t nOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t cOutputActual_ = 1;

    // c轴对齐到BlockSize
    int64_t cOutputActualAlign_ = 0;

    // 输入域大小
    int64_t hInputActual_ = 1;
    int64_t wInputActual_ = 1;
    // 输入域大小包含前后pad大小
    int64_t hInputActualPad_ = 1;
    int64_t wInputActualPad_ = 1;

    // 输入相对偏移
    int64_t nInputAxisOffset_ = 0;
    int64_t cInputAxisOffset_ = 0;
    int64_t hInputAxisOffset_ = 0;
    int64_t wInputAxisOffset_ = 0;
    // 输出相对偏移
    int64_t nOutputAxisOffset_ = 0;
    int64_t cOutputAxisOffset_ = 0;
    int64_t hOutputAxisOffset_ = 0;
    int64_t wOutputAxisOffset_ = 0;

    // WH轴索引起始点
    int64_t indexWHplanOffset_ = 0;
    // 轴循环index
    int64_t nAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 切kernel时kernel循环、大小
    int64_t hKernelIndex_ = 0;
    int64_t wKernelIndex_ = 0;
    int64_t hKernelActual_ = 0;
    int64_t wKernelActual_ = 0;

    // 存在pad时，上下左右偏移
    int64_t baseBlockLeftOffsetInOcean_ = 0;
    int64_t baseBlockRightOffsetInOcean_ = 0;
    int64_t baseBlockTopOffsetInOcean_ = 0;
    int64_t baseBlockDownOffsetInOcean_ = 0;

    // 存在pad时，上下左右偏移
    int64_t xLocalUbOffset = 0;
};

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::ParseTilingData()
{
    cInput_ = tilingData_->cInput;
    hInput_ = tilingData_->hInput;
    wInput_ = tilingData_->wInput;
    hOutput_ = tilingData_->hOutput;
    wOutput_ = tilingData_->wOutput;
    hKernel_ = tilingData_->hKernel;
    wKernel_ = tilingData_->wKernel;
    hStride_ = tilingData_->hStride;
    wStride_ = tilingData_->wStride;
    padLeft_ = tilingData_->padLeft;
    padTop_ = tilingData_->padTop;
    nOutputInner_ = tilingData_->nOutputInner;
    nOutputTail_ = tilingData_->nOutputTail;
    nOutputOuter_ = tilingData_->nOutputOuter;
    hOutputInner_ = tilingData_->hOutputInner;
    hOutputTail_ = tilingData_->hOutputTail;
    hOutputOuter_ = tilingData_->hOutputOuter;
    wOutputInner_ = tilingData_->wOutputInner;
    wOutputTail_ = tilingData_->wOutputTail;
    wOutputOuter_ = tilingData_->wOutputOuter;
    cOutputInner_ = tilingData_->cOutputInner;
    cOutputTail_ = tilingData_->cOutputTail;
    cOutputOuter_ = tilingData_->cOutputOuter;
    normalCoreProcessNum_ = tilingData_->normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData_->tailCoreProcessNum;
    usedCoreNum_ = tilingData_->usedCoreNum;
    inputBufferSize_ = tilingData_->inputBufferSize;
    maxValueBufferSize_ = tilingData_->maxValueBufferSize;
    argmaxBufferSize_ = tilingData_->argmaxBufferSize;
    isPad_ = tilingData_->isPad;
    isSplitKernel_ = tilingData_->isSplitKernel;
    hKernelInner_ = tilingData_->hKernelInner;
    hKernelTail_ = tilingData_->hKernelTail;
    hKernelOuter_ = tilingData_->hKernelOuter;
    wKernelInner_ = tilingData_->wKernelInner;
    wKernelTail_ = tilingData_->wKernelTail;
    wKernelOuter_ = tilingData_->wKernelOuter;
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
{
    ParseTilingData();
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

    pipe_->InitBuffer(inputQue_, BUFFER_NUM, inputBufferSize_);
    pipe_->InitBuffer(maxValueQue_, BUFFER_NUM, maxValueBufferSize_);
    pipe_->InitBuffer(argmaxQue_, BUFFER_NUM, argmaxBufferSize_);
    pipe_->InitBuffer(helperTBuf_, HELPER_BUFFER_SIZE);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    int64_t hwc = hOutputOuter_ * wOutputOuter_ * cOutputOuter_;
    int64_t wc = wOutputOuter_ * cOutputOuter_;

    nAxisIndex_ = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    hAxisIndex_ = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    wAxisIndex_ = baseBlockIdx / cOutputOuter_;
    cAxisIndex_ = baseBlockIdx % cOutputOuter_;

    nOutputActual_ = nAxisIndex_ == (nOutputOuter_ - 1) ? nOutputTail_ : nOutputInner_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;
    cOutputActual_ = cAxisIndex_ == (cOutputOuter_ - 1) ? cOutputTail_ : cOutputInner_;

    cOutputActualAlign_ = ops::Aligned(cOutputActual_, int64_t(BLOCK_SIZE / sizeof(T1)));

    hInputActual_ = (hOutputActual_ - 1) * hStride_ + hKernel_;
    wInputActual_ = (wOutputActual_ - 1) * wStride_ + wKernel_;
    // 输入相对偏移
    cInputAxisOffset_ = cAxisIndex_ * cOutputInner_;
    wInputAxisOffset_ = (wAxisIndex_ * wStride_ * wOutputInner_ + wKernelIndex_ * wKernelInner_) * cInput_;
    hInputAxisOffset_ = (hAxisIndex_ * hStride_ * hOutputInner_ + hKernelIndex_ * hKernelInner_) * wInput_ * cInput_;
    nInputAxisOffset_ = nAxisIndex_ * nOutputInner_ * hInput_ * wInput_ * cInput_;

    // 输出相对偏移
    cOutputAxisOffset_ = cAxisIndex_ * cOutputInner_;
    wOutputAxisOffset_ = wAxisIndex_ * wOutputInner_ * cInput_;
    hOutputAxisOffset_ = hAxisIndex_ * hOutputInner_ * wOutput_ * cInput_;
    nOutputAxisOffset_ = nAxisIndex_ * nOutputInner_ * hOutput_ * wOutput_ * cInput_;

    hKernelActual_ = hKernel_;
    wKernelActual_ = wKernel_;

    // kernel切分
    if (isSplitKernel_ == 1) {
        wInputActual_ = wKernelIndex_ == (wKernelOuter_ - 1) ? wKernelTail_ : wKernelInner_;
        hInputActual_ = hKernelIndex_ == (hKernelOuter_ - 1) ? hKernelTail_ : hKernelInner_;
        hKernelActual_ = hInputActual_;
        wKernelActual_ = wInputActual_;
    }
    hInputActualPad_ = hInputActual_;
    wInputActualPad_ = wInputActual_;

    if constexpr (IS_PAD == 1) {
        int64_t topOffset = hAxisIndex_ * hOutputInner_ * hStride_ + hKernelIndex_ * hKernelInner_ - padTop_;
        int64_t downOffset = hAxisIndex_ * hOutputInner_ * hStride_ + hKernelIndex_ * hKernelInner_ +
                             (hOutputActual_ - 1) * hStride_ + hKernelActual_ - hInput_ - padTop_;
        int64_t leftOffset = wAxisIndex_ * wOutputInner_ * wStride_ + wKernelIndex_ * wKernelInner_ - padLeft_;
        int64_t rightOffset = wAxisIndex_ * wOutputInner_ * wStride_ + wKernelIndex_ * wKernelInner_ +
                              (wOutputActual_ - 1) * wStride_ + wKernelActual_ - wInput_ - padLeft_;

        baseBlockLeftOffsetInOcean_ = leftOffset >= 0 ? 0 : -leftOffset;
        baseBlockRightOffsetInOcean_ = rightOffset >= 0 ? rightOffset : 0;
        baseBlockTopOffsetInOcean_ = topOffset >= 0 ? 0 : -topOffset;
        baseBlockDownOffsetInOcean_ = downOffset >= 0 ? downOffset : 0;
        // PAD时输入偏移
        xLocalUbOffset = baseBlockTopOffsetInOcean_ * wInputActual_ * cOutputActualAlign_ +
                         baseBlockLeftOffsetInOcean_ * cOutputActualAlign_;

        hInputActual_ = hInputActual_ - baseBlockTopOffsetInOcean_ - baseBlockDownOffsetInOcean_;
        wInputActual_ = wInputActual_ - baseBlockLeftOffsetInOcean_ - baseBlockRightOffsetInOcean_;

        hInputAxisOffset_ = baseBlockTopOffsetInOcean_ == 0 ? hInputAxisOffset_ - padTop_ * wInput_ * cInput_ : 0;
        wInputAxisOffset_ = baseBlockLeftOffsetInOcean_ == 0 ? wInputAxisOffset_ - padLeft_ * cInput_ : 0;
    }
    indexWHplanOffset_ = (hInputAxisOffset_ + wInputAxisOffset_) / cInput_;
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::CopyOut()
{
    LocalTensor<T1> maxValueLocal = maxValueQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();

    {
        DataCopyExtParams copyOutParamT;
        copyOutParamT.blockCount = nOutputActual_ * hOutputActual_ * wOutputActual_;
        copyOutParamT.blockLen = cOutputActual_ * sizeof(T1);
        copyOutParamT.srcStride = (cOutputActualAlign_ - cOutputActual_) * sizeof(T1) / BLOCK_SIZE;
        copyOutParamT.dstStride = 0;

        DataCopyPad(yGm_[nOutputAxisOffset_ + hOutputAxisOffset_ + wOutputAxisOffset_ + cOutputAxisOffset_],
                    maxValueLocal, copyOutParamT);
    }

    {
        DataCopyExtParams copyOutParamT;
        copyOutParamT.blockCount = nOutputActual_ * hOutputActual_ * wOutputActual_;
        copyOutParamT.blockLen = cOutputActual_ * sizeof(T2);
        copyOutParamT.srcStride = (cOutputActualAlign_ - cOutputActual_) * sizeof(T2) / BLOCK_SIZE;
        copyOutParamT.dstStride = 0;
        DataCopyPad(argmaxGm_[nOutputAxisOffset_ + hOutputAxisOffset_ + wOutputAxisOffset_ + cOutputAxisOffset_],
                    argmaxLocal, copyOutParamT);
    }
    maxValueQue_.FreeTensor(maxValueLocal);
    argmaxQue_.FreeTensor(argmaxLocal);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::FillPadNegVF(__local_mem__ T1* xLocalAddr)
{
    int32_t top = baseBlockTopOffsetInOcean_;
    int32_t left = baseBlockLeftOffsetInOcean_;
    int32_t right = baseBlockRightOffsetInOcean_;
    int32_t down = baseBlockDownOffsetInOcean_;
    int64_t wInputActual = wInputActual_;
    int64_t hInputActual = hInputActual_;
    int32_t cOutputActualAlign = cOutputActualAlign_;
    int32_t hInputActualAmend = (hOutputActual_ - 1) * hStride_ + hKernel_;
    int32_t wInputActualAmend = (wOutputActual_ - 1) * wStride_ + wKernel_;
    uint32_t computeSize = platform::GetVRegSize() / sizeof(T1);

    uint32_t topCount = top * wInputActualAmend * cOutputActualAlign;
    uint16_t topRepeatTimes = (topCount + computeSize - 1) / computeSize;

    int32_t leftSingleRowCount = left * cOutputActualAlign;
    uint16_t leftSingleRowRepeatTimes = (leftSingleRowCount + computeSize - 1) / computeSize;
    int32_t leftStartOffset = topCount;

    int32_t rightSingleRowCount = right * cOutputActualAlign;
    uint16_t rightSingleRowRepeatTimes = (rightSingleRowCount + computeSize - 1) / computeSize;
    int32_t rightStartOffset = topCount + (wInputActual + left) * cOutputActualAlign;

    uint32_t downCount = down * wInputActualAmend * cOutputActualAlign;
    uint16_t downRepeatTimes = (downCount + computeSize - 1) / computeSize;
    int32_t downStartOffset = (hInputActual + top) * wInputActualAmend * cOutputActualAlign;
    uint16_t nOutputActual = nOutputActual_;
    int32_t nStartOffset = hInputActualAmend * wInputActualAmend * cOutputActualAlign;
    __VEC_SCOPE__

    {
        AscendC::MicroAPI::RegTensor<T1> negInfReg;
        DuplicateNegInfReg(negInfReg);
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            // top
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(topCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }

            // left
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffset = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(leftCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + leftOffset + i * computeSize, negInfReg, preg);
                }
            }

            // right
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffset = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(rightCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + rightOffset + i * computeSize, negInfReg, preg);
                }
            }

            // down
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(downCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg, preg);
            }
        }
    }
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::CopyIn()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();

    int64_t nOutputActual = nOutputActual_;
    int64_t hInputWithPad = (hInputActual_ + baseBlockTopOffsetInOcean_ + baseBlockDownOffsetInOcean_);
    int64_t wInputWithPad = (wInputActual_ + baseBlockLeftOffsetInOcean_ + baseBlockRightOffsetInOcean_);
    int64_t cOutputActualAlign = cOutputActualAlign_;
    int64_t xGmOffset = nInputAxisOffset_ + hInputAxisOffset_ + wInputAxisOffset_ + cInputAxisOffset_;

    LoopModeParams loopParams;
    loopParams.loop2Size = nOutputActual_;
    loopParams.loop2SrcStride = hInput_ * wInput_ * cInput_ * sizeof(T1);
    loopParams.loop2DstStride = hInputWithPad * wInputWithPad * cOutputActualAlign_ * sizeof(T1);

    loopParams.loop1Size = hInputActual_;
    loopParams.loop1SrcStride = wInput_ * cInput_ * sizeof(T1);
    loopParams.loop1DstStride = wInputWithPad * cOutputActualAlign_ * sizeof(T1);

    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = wInputActual_;
    copyExtParams.blockLen = cOutputActual_ * sizeof(T1);
    copyExtParams.srcStride = (cInput_ - cOutputActual_) * sizeof(T1);
    copyExtParams.dstStride = 0;
    DataCopyPadExtParams<T1> copyPadExtparams;
    copyPadExtparams.isPad = false;
    DataCopyPad(xLocal[xLocalUbOffset], xGm_[xGmOffset], copyExtParams, copyPadExtparams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue_.EnQue(xLocal);
}

}  // namespace MaxPoolWithArgmaxNHWC
#endif  // MAX_POOL3D_GRAD_NDHWC_KERNEL_H_