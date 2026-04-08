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
#include "max_pool3d_grad_small_kernel_scatter.h"
#include "max_pool3d_grad_nhwc_kernel_base.h"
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
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grad, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void FillPadNegVF(__local_mem__ T1* xLocalAddr);
    __aicore__ inline void CopyOut();

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> argmaxQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<TPosition::VECCALC> helperTBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;

    const Pool3DGradNameSpace::Pool3DGradNDHWCTilingData* tilingData_;
    uint32_t blockIdx_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(T1) >= BLOCK_SIZE / sizeof(T2) ? BLOCK_SIZE / sizeof(T1) : BLOCK_SIZE / sizeof(T2);
    constexpr static int64_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T2 = V_REG_SIZE / sizeof(T2);

    // 输出域大小
    int64_t nOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t cOutputActual_ = 1;

    // c轴对齐到BlockSize
    int64_t cOutputActualAlign_ = 0;

    // grad大小
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t hGradActualStart_ = 0;
    int64_t wGradActualStart_ = 0;

    // 输入域大小
    int64_t hInputActual_ = 1;
    int64_t wInputActual_ = 1;
    // 输入域大小包含前后pad大小
    int64_t hInputActualPad_ = 1;
    int64_t wInputActualPad_ = 1;
     // grad相对偏移
    int64_t cGradAxisOffset_ = 0;
    int64_t wGradAxisOffset_ = 0;
    int64_t hGradAxisOffset_ = 0;
    int64_t nGradAxisOffset_ = 0;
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

    // 存在pad时，上下左右偏移
    int64_t baseBlockLeftOffsetInOcean_ = 0;
    int64_t baseBlockRightOffsetInOcean_ = 0;
    int64_t baseBlockTopOffsetInOcean_ = 0;
    int64_t baseBlockDownOffsetInOcean_ = 0;

    // 存在pad时，上下左右偏移
    int64_t xLocalUbOffset = 0;

    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
};

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::Init(GM_ADDR x, GM_ADDR grad, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T2*)y);

    pipe_->InitBuffer(inputQue_, BUFFER_NUM, tilingData_->inputBufferSize);
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->gradBufferSize);
    pipe_->InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_->argmaxBufferSize);
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(helperTBuf_, HELPER_BUFFER_SIZE);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;
    int64_t hwc = tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter;
    int64_t wc = tilingData_->wOutputOuter * tilingData_->cOutputOuter;

    // 输出索引和大小计算
    nAxisIndex_ = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    hAxisIndex_ = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    wAxisIndex_ = baseBlockIdx / tilingData_->cOutputOuter;
    cAxisIndex_ = baseBlockIdx % tilingData_->cOutputOuter;

    nOutputActual_ = nAxisIndex_ == (tilingData_->nOutputOuter - 1) ? tilingData_->nOutputTail : tilingData_->nOutputInner;
    hOutputActual_ = hAxisIndex_ == (tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail : tilingData_->hOutputInner;
    wOutputActual_ = wAxisIndex_ == (tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail : tilingData_->wOutputInner;
    cOutputActual_ = cAxisIndex_ == (tilingData_->cOutputOuter - 1) ? tilingData_->cOutputTail : tilingData_->cOutputInner;

    cOutputActualAlign_ = ops::Aligned(cOutputActual_, int64_t(BLOCK_SIZE / sizeof(T1)));

    // grad索引和处理数计算
    hGradActualStart_ = PStart(
        hAxisIndex_ * tilingData_->hOutputInner, tilingData_->padH, tilingData_->hKernel, 1, tilingData_->hStride);
    int64_t hGradActualEnd = PEnd(
        hAxisIndex_ * tilingData_->hOutputInner + hOutputActual_ - 1, tilingData_->padH, tilingData_->hStride,
        tilingData_->hGrad);
    wGradActualStart_ = PStart(
        wAxisIndex_ * tilingData_->wOutputInner, tilingData_->padW, tilingData_->wKernel, 1, tilingData_->wStride);
    int64_t wGradActualEnd = PEnd(
        wAxisIndex_ * tilingData_->wOutputInner + wOutputActual_ - 1, tilingData_->padW, tilingData_->wStride,
        tilingData_->wGrad);
    wGradActual_ = wGradActualEnd - wGradActualStart_;
    hGradActual_ = hGradActualEnd - hGradActualStart_;

    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    // grad相对偏移
    cGradAxisOffset_ = cAxisIndex_ * tilingData_->cOutputInner;
    wGradAxisOffset_ = wGradActualStart_ * tilingData_->cOutput;
    hGradAxisOffset_ = hGradActualStart_ * tilingData_->wArgmax * tilingData_->cOutput;
    nGradAxisOffset_ = nAxisIndex_ * tilingData_->nOutputInner * tilingData_->hArgmax * tilingData_->wArgmax * tilingData_->cOutput;

    // 输出相对偏移
    cOutputAxisOffset_ = cAxisIndex_ * tilingData_->cOutputInner;
    wOutputAxisOffset_ = wAxisIndex_ * tilingData_->wOutputInner * tilingData_->cOutput;
    hOutputAxisOffset_ = hAxisIndex_ * tilingData_->hOutputInner * tilingData_->wOutput * tilingData_->cOutput;
    nOutputAxisOffset_ = nAxisIndex_ * tilingData_->nOutputInner * tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput;

    // 输入相对偏移
    hInputActual_ = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    wInputActual_ = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;

    cInputAxisOffset_ = cOutputAxisOffset_;
    wInputAxisOffset_ = wGradAxisOffset_ * tilingData_->wStride;
    hInputAxisOffset_ = hGradAxisOffset_ * tilingData_->hStride;
    nInputAxisOffset_ = nOutputAxisOffset_;

    hInputActualPad_ = hInputActual_;
    wInputActualPad_ = wInputActual_;

    if constexpr (IS_PAD == 1) {
        int64_t topOffset = hGradActualStart_ * tilingData_->hStride - tilingData_->padH;
        int64_t downOffset =
            hGradActualStart_ * tilingData_->hStride + hInputActualPad_ - tilingData_->hOutput - tilingData_->padH;
        int64_t leftOffset = wGradActualStart_ * tilingData_->wStride - tilingData_->padW;
        int64_t rightOffset =
            wGradActualStart_ * tilingData_->wStride + wInputActualPad_ - tilingData_->wOutput - tilingData_->padW;

        // 计算输入在pad区域的数量
        baseBlockLeftOffsetInOcean_ = leftOffset >= 0 ? 0 : -leftOffset;
        baseBlockRightOffsetInOcean_ = rightOffset >= 0 ? rightOffset : 0;
        baseBlockTopOffsetInOcean_ = topOffset >= 0 ? 0 : -topOffset;
        baseBlockDownOffsetInOcean_ = downOffset >= 0 ? downOffset : 0;
        // PAD时输入偏移
        xLocalUbOffset = baseBlockTopOffsetInOcean_ * wInputActual_ * cOutputActualAlign_ +
                         baseBlockLeftOffsetInOcean_ * cOutputActualAlign_;

        hInputActual_ = hInputActual_ - baseBlockTopOffsetInOcean_ - baseBlockDownOffsetInOcean_;
        wInputActual_ = wInputActual_ - baseBlockLeftOffsetInOcean_ - baseBlockRightOffsetInOcean_;

        hInputAxisOffset_ = baseBlockTopOffsetInOcean_ == 0 ? hInputAxisOffset_ - tilingData_->padH * tilingData_->wOutput * tilingData_->cOutput : 0;
        wInputAxisOffset_ = baseBlockLeftOffsetInOcean_ == 0 ? wInputAxisOffset_ - tilingData_->padW * tilingData_->cOutput : 0;
    }
    indexWHplanOffset_ = (hInputAxisOffset_ + wInputAxisOffset_) / tilingData_->cOutput;
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, static_cast<T1>(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}


template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::Process()
{
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }

    int64_t curCoreProcessNum =
        (this->blockIdx_ + 1 == this->usedCoreNum_) ? this->tailCoreProcessNum_ : this->normalCoreProcessNum_;
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum; loopNum++) {
        ScalarCompute(loopNum);
        if (hGradActual_ <= 0 || wGradActual_ <= 0) {
            ProcessNoArgmaxBlock();
            continue;
        }
        CopyIn();
        ComputeArgmax();
        ComputeOut();
        CopyOut();
    }
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::ComputeArgmax()
{
    LocalTensor<T1> xLocal = inputQue_.template DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.template AllocTensor<T2>();
    LocalTensor<uint32_t> helpTensor = helperTBuf_.template Get<uint32_t>();

    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    if constexpr (IS_PAD == 1) {
        FillPadNegVF(xAddr);
    }

    uint16_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    if (this->wOutputActual_ * this->cOutput * DOUBLE > repeatElm) { // 拼w，并发wc
        ComputeSingleRow(xAddr, maxValueAddr, argmaxAddr);
    } else {
        if constexpr (std::is_same<T2, int64_t>::value) { // 拼hw，并发hwc
            ComputeMultiRowForInt64(xAddr, maxValueAddr, argmaxAddr, helpAddr);
        } else {
            ComputeMultiRow(xAddr, maxValueAddr, argmaxAddr);
        }
    }

    inputQue_.template FreeTensor(xLocal);
    argmaxQue_.template EnQue(argmaxLocal);
    helperTBuf_.template FreeTensor(helpTensor);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::FillPadNegVF(__local_mem__ T1* xLocalAddr)
{
    int32_t top = baseBlockTopOffsetInOcean_;
    int32_t left = baseBlockLeftOffsetInOcean_;
    int32_t right = baseBlockRightOffsetInOcean_;
    int32_t down = baseBlockDownOffsetInOcean_;
    int64_t wInputActual = wInputActual_;
    int64_t hInputActual = hInputActual_;
    int32_t cOutputActualAlign = cOutputActualAlign_;
    int32_t hInputActualAmend = (hOutputActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    int32_t wInputActualAmend = (wOutputActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;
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
        SetNegInfReg(negInfReg);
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
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::CopyIn()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();

    int64_t xGmOffset = nInputAxisOffset_ + hInputAxisOffset_ + wInputAxisOffset_ + cInputAxisOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    // copy in x
    LoopModeParams loopParams;
    loopParams.loop2Size = nOutputActual_;
    loopParams.loop2SrcStride = tilingData_->hInput * tilingData_->wInput * tilingData_->cOutput * sizeof(T1);
    loopParams.loop2DstStride = hInputActualPad_ * wInputActualPad_ * cOutputActualAlign_ * sizeof(T1);

    loopParams.loop1Size = hInputActual_;
    loopParams.loop1SrcStride = tilingData_->wInput * tilingData_->cOutput * sizeof(T1);
    loopParams.loop1DstStride = wInputActualPad_ * cOutputActualAlign_ * sizeof(T1);

    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = wInputActual_;
    copyExtParams.blockLen = cOutputActual_ * sizeof(T1);
    copyExtParams.srcStride = (tilingData_->cOutput - cOutputActual_) * sizeof(T1);
    copyExtParams.dstStride = 0;

    DataCopyPad(xLocal[xLocalUbOffset], xGm_[xGmOffset], copyExtParams, paramsT1);

    // copy in grad
    int64_t gradGmOffset = nGradAxisOffset_ + hGradAxisOffset_ + wGradAxisOffset_ + cGradAxisOffset_;
    loopParams.loop2Size = nOutputActual_;
    loopParams.loop2SrcStride = tilingData_->hArgmax * tilingData_->wArgmax * tilingData_->cOutput * sizeof(T1);
    loopParams.loop2DstStride = hGradActual_ * wGradActual_ * cOutputActualAlign_ * sizeof(T1);

    loopParams.loop1Size = hGradActual_;
    loopParams.loop1SrcStride = tilingData_->wArgmax * tilingData_->cOutput * sizeof(T1);
    loopParams.loop1DstStride = wGradActual_ * cOutputActualAlign_ * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    copyExtParams.blockCount = wGradActual_;
    copyExtParams.blockLen = cOutputActual_ * sizeof(T1);
    copyExtParams.srcStride = (tilingData_->cOutput - cOutputActual_) * sizeof(T1);
    copyExtParams.dstStride = 0;

    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamT1, paramsT1);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();

    int64_t outputPlaneSize = tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput;
    int64_t outputGmOffset = nOutputAxisOffset_ + hOutputAxisOffset_ + wOutputAxisOffset_ + cOutputAxisOffset_;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop2SrcStride = hOutputActual_ * wOutputActual_ * cOutputActualAlign_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = outputPlaneSize * sizeof(T1);

    loopModeParamsT1.loop1Size = hOutputActual_;
    loopModeParamsT1.loop1SrcStride = wOutputActual_ * cOutputActualAlign_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(wOutputActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, NANPROP>::ComputeSingleRow(
    __local_mem__ T1* xAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    uint16_t wStride = static_cast<uint16_t>(this->wStride_);
    uint16_t padH = static_cast<uint16_t>(this->padH_);
    uint16_t padW = static_cast<uint16_t>(this->padW_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    uint16_t wOutputActual = static_cast<uint16_t>(this->wOutputActual_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputActualAlign_);

    uint16_t loopN = this->nOutputActual_;
    uint16_t loopH = this->hOutputActual_;

    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t wFactor = repeatElm / this->cInput_;
    wFactor = wFactor > this->wOutputActual_ ? this->wOutputActual_ : wFactor;
    uint16_t loopW = static_cast<uint16_t>(this->wOutputActual_ / wFactor);
    uint16_t tailW = static_cast<uint16_t>(this->wOutputActual_ - loopW * wFactor);

    int32_t hInputActualAmend = (this->hOutputActual_ - 1) * this->hStride_ + this->hKernel_;
    int32_t wInputActualAmend = (this->wOutputActual_ - 1) * this->wStride_ + this->wKernel_;
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * this->cOutputActualAlign_;

    int64_t wBlockArgmaxOffset = this->wAxisIndex_ * this->wStride_ * this->wOutputInner_;
    int64_t hBlockArgmaxOffset = this->hAxisIndex_ * this->hStride_ * this->hOutputInner_;

    uint32_t oneLoopStrideH = static_cast<uint32_t>(
        this->hStride_ * wInputActualAmend * this->cOutputActualAlign_); // 输入H方向每次循环的stride
    uint32_t oneLoopStrideW =
        static_cast<uint32_t>(this->wStride_ * wFactor * this->cOutputActualAlign_); // 输入W方向每次循环stride
    uint32_t oneLoopElements = static_cast<uint32_t>(wFactor * this->cInput_); // 一次循环处理的输出元素
    uint32_t tailLoopElements = tailW * this->cInput_;

    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(this->hOutputActual_ * this->wOutputActual_ * this->cOutputActualAlign_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * this->cOutputActualAlign_);

    int32_t num1D = this->cInput_;
    int32_t rate2D = this->wStride_ * this->cOutputActualAlign_;
    int32_t argmaxNum1D = this->cInput_;
    T2 argmaxRate2D = this->wStride_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = this->cOutputActualAlign_;

    for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> gatterStartIdx;
            MicroAPI::RegTensor<T2> argmaxHStart;
            MicroAPI::RegTensor<T2> argmaxWStart;
            MicroAPI::RegTensor<uint32_t> scatterStartIdx;
            MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

            CalGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate2D, num1D);
            CalGatterIndex2D<T2>(argmaxWStart, argmaxRate2D, static_cast<T2>(argmaxNum1D), 0);
            MicroAPI::Duplicate(argmaxHStart, 0);
            CalGatterIndex2D<int32_t>(
                (MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

            MicroAPI::Adds(gatterStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t i = 0; i < loopH; i++) {
                int32_t hOffset = i * oneLoopStrideH;
                T2 argmaxHOffset = i * hStride + hBlockArgmaxOffset;

                for (uint16_t j = 0; j < loopW; j++) {
                    int32_t wOffset = j * oneLoopStrideW;
                    T2 argmaxWOffset = j * wStride * wFactor + wBlockArgmaxOffset;
                    int32_t gatterIndexOffset = hOffset + wOffset;
                    int32_t scatterOffset = (j * wFactor + i * wOutputActual) * alignedC;

                    MaxPoolWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                        xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset,
                        gatterStartIdx, oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset,
                        scatterStartIdx, scatterOffset, padH, padW, wInput);
                }

                // tail w
                int32_t wOffset = loopW * oneLoopStrideW;
                T2 argmaxWOffset = loopW * wStride * wFactor + wBlockArgmaxOffset;
                int32_t gatterIndexOffset = hOffset + wOffset;
                int32_t scatterOffset = (loopW * wFactor + i * wOutputActual) * alignedC;

                MaxPoolWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                    xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterStartIdx,
                    tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterStartIdx,
                    scatterOffset, padH, padW, wInput);
            }
        }
    }
}

template <typename T1, typename T2, uint32_t IS_PAD>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD>::ComputeMultiRow(
    __local_mem__ T1* xAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    uint16_t padH = static_cast<uint16_t>(this->padTop_);
    uint16_t padW = static_cast<uint16_t>(this->padLeft_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    uint16_t wOutputActual = static_cast<uint16_t>(this->wOutputActual_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(this->nOutputActual_);
    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (this->wOutputActual_ * this->cInput_));
    hFactor = hFactor > this->hOutputActual_ ? this->hOutputActual_ : hFactor;
    uint16_t loopH = static_cast<uint16_t>(this->hOutputActual_ / hFactor);
    uint16_t tailH = static_cast<uint16_t>(this->hOutputActual_ - loopH * hFactor);

    int32_t hInputActualAmend = (this->hOutputActual_ - 1) * this->hStride_ + this->hKernel_;
    int32_t wInputActualAmend = (this->wOutputActual_ - 1) * this->wStride_ + this->wKernel_;
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * this->cOutputActualAlign_;

    int64_t wBlockArgmaxOffset = this->wAxisIndex_ * this->wStride_ * this->wOutputInner_;
    int64_t hBlockArgmaxOffset = this->hAxisIndex_ * this->hStride_ * this->hOutputInner_;

    uint32_t oneLoopStrideH =
        static_cast<uint32_t>(hFactor * this->hStride_ * wInputActualAmend * this->cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * this->wOutputActual_ * this->cInput_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * this->wOutputActual_ * this->cInput_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * this->cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(this->hOutputActual_ * this->wOutputActual_ * this->cOutputActualAlign_);

    int32_t num1D = this->cInput_;
    int32_t rate2D = this->wStride_ * this->cOutputActualAlign_;
    int32_t num2D = this->wOutputActual_ * this->cInput_;
    int32_t rate3D = this->hStride_ * wInputActualAmend * this->cOutputActualAlign_;
    T2 argmaxNum1D = this->cInput_;
    T2 argMaxRate2D = this->wStride_;
    T2 argMaxNum2D = this->wOutputActual_ * this->cInput_;
    T2 argHRate3D = this->hStride_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = this->cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate3D, num2D, rate2D, num1D);
        GenGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        GenGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            // 校正N
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t j = 0; j < loopH; j++) {
                int32_t gatterIndexOffset = j * oneLoopStrideH;
                T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = j * hFactor * wOutputActual * alignedC;

                MaxPoolWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                    xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset,
                    gatterNStartIdx, oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset,
                    scatterNStartIdx, scatterOffset, padH, padW, wInput);
            }

            // tail H
            int32_t gatterIndexOffset = loopH * oneLoopStrideH;
            T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopH * hFactor * wOutputActual * alignedC;

            MaxPoolWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, padH, padW, wInput);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPoolWithArgmaxV3SmallC<T1, T2, IS_PAD>::ComputeMultiRowForInt64(
    __local_mem__ T1* xAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    uint16_t padH = static_cast<uint16_t>(this->padTop_);
    uint16_t padW = static_cast<uint16_t>(this->padLeft_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    uint16_t wOutputActual = static_cast<uint16_t>(this->wOutputActual_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(this->nOutputActual_);
    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (this->wOutputActual_ * this->cInput_));
    hFactor = hFactor > this->hOutputActual_ ? this->hOutputActual_ : hFactor;
    uint16_t loopH = static_cast<uint16_t>(this->hOutputActual_ / hFactor);
    uint16_t tailH = static_cast<uint16_t>(this->hOutputActual_ - loopH * hFactor);

    int32_t hInputActualAmend = (this->hOutputActual_ - 1) * this->hStride_ + this->hKernel_;
    int32_t wInputActualAmend = (this->wOutputActual_ - 1) * this->wStride_ + this->wKernel_;
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * this->cOutputActualAlign_;

    int64_t wBlockArgmaxOffset = this->wAxisIndex_ * this->wStride_ * this->wOutputInner_;
    int64_t hBlockArgmaxOffset = this->hAxisIndex_ * this->hStride_ * this->hOutputInner_;

    uint32_t oneLoopStrideH =
        static_cast<uint32_t>(hFactor * this->hStride_ * wInputActualAmend * this->cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * this->wOutputActual_ * this->cInput_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * this->wOutputActual_ * this->cInput_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * this->cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(this->hOutputActual_ * this->wOutputActual_ * this->cOutputActualAlign_);

    int32_t num1D = this->cInput_;
    int32_t rate2D = this->wStride_ * this->cOutputActualAlign_;
    int32_t num2D = this->wOutputActual_ * this->cInput_;
    int32_t rate3D = this->hStride_ * wInputActualAmend * this->cOutputActualAlign_;
    T2 argmaxNum1D = this->cInput_;
    T2 argMaxRate2D = this->wStride_;
    T2 argMaxNum2D = this->wOutputActual_ * this->cInput_;
    T2 argHRate3D = this->hStride_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = this->cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate3D, num2D, rate2D, num1D);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), scatterStartIdx, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        GenGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);

        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE, (MicroAPI::RegTensor<uint32_t>&)argmaxHStart,
            maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
        AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE);
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            // 校正N
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t j = 0; j < loopH; j++) {
                int32_t gatterIndexOffset = j * oneLoopStrideH;
                T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = j * hFactor * wOutputActual * alignedC;

                MaxPoolWithArgMaxV3GatherImpl<T1, T2, IS_PAD>(
                    xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset,
                    gatterNStartIdx, oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset,
                    scatterNStartIdx, scatterOffset, padH, padW, wInput);
            }

            // tail H
            int32_t gatterIndexOffset = loopH * oneLoopStrideH;
            T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopH * hFactor * wOutputActual * alignedC;

            MaxPoolWithArgMaxV3GatherImpl<T1, T2, IS_PAD>(
                xAddr, maxValueAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, padH, padW, wInput);
        }
    }
}
}  // namespace MaxPoolWithArgmaxNHWC
#endif  // MAX_POOL3D_GRAD_NDHWC_KERNEL_H_