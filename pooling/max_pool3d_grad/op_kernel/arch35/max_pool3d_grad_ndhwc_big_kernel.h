/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel.h
 * \brief MaxPool3DGrad NDHWC vector kernel: big-kernel forward + scatter backward.
 *
 * Forward (big kernel, per-output-position window scan with argmax):
 *   ForwardBigKernel -> CalcKernelSize (3-axis clip, offsets carry cDim_) ->
 *   NoSplit / SplitKernelProcess (D->H->W split ladder, maxCount includes C) ->
 *   ComputeSingleArgmax<MERGE> (per-channel-lane strided LoadAlign + GT/NE/Select tracking).
 *
 * Backward (correctness-first, single unified variant):
 *   BackwardScatter -> BackwardCompute: lanes = [concW windows][C channels];
 *   per window batch, gather grads lanes, rebase the per-channel argmax (DHW-flat)
 *   to the y-tile offset via b32 Reg::Div on global inHw/inW recombined with tile
 *   strides, accumulate Gather+Add+Scatter into the zero-inited fp32 y tile.
 *
 * Buffers: argmaxBuff persistent; sharedBuf = max(input, grad+output), forward/backward
 * time-multiplexed via TBufPool alias with Init/Reset per stage.
 *
 * Small-kernel shapes (C large or kv < 128) are gated off at the tiling layer and
 * fall back to the SIMT path; this file implements the big-kernel template only.
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"
#include "../../pool_3d_common/arch35/pool_big_kernel_utils.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

// Gather 模式常量
constexpr int64_t GATHER_SINGLE_ROW = 0;
constexpr int64_t GATHER_MULTI_ROW = 1;
constexpr int64_t GATHER_MULTI_PLANE = 2;
constexpr int64_t GATHER_MULTI_BATCH = 3;

// Buffer 常量
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int32_t HELP_BUFFER = 5120;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBigKernel {
public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

private:
    // 正向阶段方法（大 kernel 逐位置窗口扫描）
    __aicore__ inline void Forward();
    __aicore__ inline void ForwardBigKernel();
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                                int64_t curOriginIndex, int64_t argmaxOffset);
    __aicore__ inline void SplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                              int64_t curOriginIndex, int64_t argmaxOffset);
    template <bool MERGE>
    __aicore__ inline void ComputeSingleArgmax(int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    __aicore__ inline void InitMergeBuffer(int64_t argmaxOffset, int64_t initIndex);
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD);
    __aicore__ inline void CopyInSingleRow_3D(int64_t offset, int64_t blockLen);

    // 反向阶段方法
    __aicore__ inline void Backward();
    __aicore__ inline void InitForwardStageBuffers();
    __aicore__ inline void InitBackwardStageBuffers();
    __aicore__ inline void BackwardScatter();
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void BackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void BwdGatherAm(__ubuf__ INDEX_T* amBaseAddr, int32_t cCnt, uint32_t maskCount,
                                       Reg::RegTensor<int32_t>& amReg, Reg::RegTensor<int32_t>& cLaneReg);
    __aicore__ inline void BwdGatherGrad(__ubuf__ T* gradBaseAddr, int32_t cAligned, uint32_t maskCount,
                                         Reg::RegTensor<T>& gReg, Reg::RegTensor<float>& gF32Reg);
    __aicore__ inline void BwdRebase(Reg::RegTensor<int32_t>& amReg, Reg::RegTensor<int32_t>& cLaneReg,
                                     int32_t flatBase, int32_t inHw, int32_t inW, int32_t yPlaneD, int32_t yPlaneHw,
                                     int32_t cAligned, uint32_t maskCount, Reg::RegTensor<int32_t>& offReg);
    __aicore__ inline void BwdScatter(__ubuf__ float* yTileAddr, Reg::RegTensor<int32_t>& offReg,
                                      Reg::RegTensor<T>& gReg, Reg::RegTensor<float>& gF32Reg, uint32_t maskCount);
    __aicore__ inline void CopyOut();

    // 辅助方法
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride);
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize);

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;

    // Pipe
    TPipe pipe_;

    // Global tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<INDEX_T> argmaxGm_;

    // 持久化 buffer（跨 forward/backward）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> maxValBufBigKernel_;
    constexpr static int64_t MERGE_BUF_MIN_FLOATS = 64;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;

    // 当前 tile 信息
    int64_t blockIdx_ = 0;
    int64_t loopNum_ = 0;
    int64_t curCoreProcessNum_ = 0;

    // 输出 tile 位置 (5级分解: N → C → D → H → W)
    int64_t nAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 输出 tile 实际大小
    int64_t nOutputActual_ = 0;
    int64_t cOutputActual_ = 0;
    int64_t cOutputAligned_ = 0;
    int64_t dOutputActual_ = 0;
    int64_t hOutputActual_ = 0;
    int64_t wOutputActual_ = 0;

    // C 轴偏移
    int64_t cAxisGradOffset_ = 0;

    // 输入范围（从输出反推）
    int64_t dArgmaxActualStart_ = 0;
    int64_t dArgmaxActualEnd_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t hArgmaxActualEnd_ = 0;
    int64_t wArgmaxActualStart_ = 0;
    int64_t wArgmaxActualEnd_ = 0;

    int64_t dArgmaxActual_ = 0;
    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;

    // NDHWC 专属
    int64_t cDim_ = 0;

    // 大 kernel 专属
    int64_t isBigKernel_ = 0;
    int64_t maxCount_ = 0;

    // 正向阶段偏移
    int64_t highInputOffset_ = 0;
    int64_t forwardDInputOffset_ = 0;
    int64_t forwardHInputOffset_ = 0;
    int64_t forwardWInputOffset_ = 0;

    // 输入 pad 大小
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;

    // Padding 偏移
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;
    int64_t frontOffsetToInputFront_ = 0;
    int64_t backOffsetToInputBack_ = 0;
    int64_t dInputActualNoPad_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;

    // 辅助变量
    bool isPad_ = false;
    int64_t vlT2_ = 0;
    int64_t vlT1_ = 0;
    int64_t argmaxBufferSize_ = 0;
};

} // namespace MaxPool3DGradNDHWCNameSpace

#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, const Pool3DGradNDHWCTilingData& tilingData)
{
    tilingData_ = tilingData;

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    argmaxGm_.SetGlobalBuffer((__gm__ INDEX_T*)origY);

    cDim_ = tilingData_.cDim;
    curCoreProcessNum_ = (static_cast<int64_t>(blockIdx_) == tilingData_.base.usedCoreNum - 1) ?
                             tilingData_.base.tailCoreProcessNum :
                             tilingData_.base.normalCoreProcessNum;
    isBigKernel_ = tilingData_.isBigKernel;

    // 1. 持久化 buffer（跨 forward/backward）
    pipe_.InitBuffer(argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);

    // 2. TBufPool alias: forward/backward 分时复用同一块 UB
    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    int64_t backwardSize = tilingData_.base.gradBufferSize * BUFFER_NUM +
                           tilingData_.base.outputBufferSize * BUFFER_NUM;
    totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;

    pipe_.InitBufPool(forwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_));
    pipe_.InitBufPool(backwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_), forwardBufPool_); // alias

    // 3. 大 kernel 专属变量
    if (isBigKernel_) {
        maxCount_ = tilingData_.base.inputBufferSize / sizeof(T);
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);

        // === Forward: input → per-position window scan → argmax ===
        InitForwardStageBuffers();
        Forward();
        forwardBufPool_.Reset();

        // === Backward: grad → Scatter → output ===
        InitBackwardStageBuffers();
        CopyInGrad();
        Backward();
        CopyOut();
        backwardBufPool_.Reset();
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_.base.normalCoreProcessNum + loopNum;

    // 5D 分解: N → C → D → H → W
    int64_t cOuter = tilingData_.cOutputOuter;
    int64_t dOuter = tilingData_.base.dOutputOuter;
    int64_t hOuter = tilingData_.base.hOutputOuter;
    int64_t wOuter = tilingData_.base.wOutputOuter;

    nAxisIndex_ = baseBlockIdx / (cOuter * dOuter * hOuter * wOuter);
    int64_t rem1 = baseBlockIdx % (cOuter * dOuter * hOuter * wOuter);
    cAxisIndex_ = rem1 / (dOuter * hOuter * wOuter);
    int64_t rem2 = rem1 % (dOuter * hOuter * wOuter);
    dAxisIndex_ = rem2 / (hOuter * wOuter);
    int64_t rem3 = rem2 % (hOuter * wOuter);
    hAxisIndex_ = rem3 / wOuter;
    wAxisIndex_ = rem3 % wOuter;

    // 计算实际大小（处理尾部）
    nOutputActual_ = (nAxisIndex_ == tilingData_.base.highAxisOuter - 1) ? tilingData_.base.highAxisTail :
                                                                           tilingData_.base.highAxisInner;
    cOutputActual_ = (cAxisIndex_ == cOuter - 1) ? tilingData_.cOutputTail : tilingData_.cOutputInner;
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    cOutputAligned_ = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    dOutputActual_ = (dAxisIndex_ == dOuter - 1) ? tilingData_.base.dOutputTail : tilingData_.base.dOutputInner;
    hOutputActual_ = (hAxisIndex_ == hOuter - 1) ? tilingData_.base.hOutputTail : tilingData_.base.hOutputInner;
    wOutputActual_ = (wAxisIndex_ == wOuter - 1) ? tilingData_.base.wOutputTail : tilingData_.base.wOutputInner;

    // 从输出反推输入范围
    dArgmaxActualStart_ = PStart(dAxisIndex_ * tilingData_.base.dOutputInner, tilingData_.base.padD,
                                 tilingData_.base.dKernel, tilingData_.base.dilationD, tilingData_.base.dStride);
    dArgmaxActualEnd_ = PEnd(dAxisIndex_ * tilingData_.base.dOutputInner + dOutputActual_ - 1, tilingData_.base.padD,
                             tilingData_.base.dStride, tilingData_.base.dArgmax);
    hArgmaxActualStart_ = PStart(hAxisIndex_ * tilingData_.base.hOutputInner, tilingData_.base.padH,
                                 tilingData_.base.hKernel, tilingData_.base.dilationH, tilingData_.base.hStride);
    hArgmaxActualEnd_ = PEnd(hAxisIndex_ * tilingData_.base.hOutputInner + hOutputActual_ - 1, tilingData_.base.padH,
                             tilingData_.base.hStride, tilingData_.base.hArgmax);
    wArgmaxActualStart_ = PStart(wAxisIndex_ * tilingData_.base.wOutputInner, tilingData_.base.padW,
                                 tilingData_.base.wKernel, tilingData_.base.dilationW, tilingData_.base.wStride);
    wArgmaxActualEnd_ = PEnd(wAxisIndex_ * tilingData_.base.wOutputInner + wOutputActual_ - 1, tilingData_.base.padW,
                             tilingData_.base.wStride, tilingData_.base.wArgmax);

    dArgmaxActual_ = dArgmaxActualEnd_ - dArgmaxActualStart_;
    hArgmaxActual_ = hArgmaxActualEnd_ - hArgmaxActualStart_;
    wArgmaxActual_ = wArgmaxActualEnd_ - wArgmaxActualStart_;

    // C 轴偏移
    cAxisGradOffset_ = cAxisIndex_ * tilingData_.cOutputInner;

    // 辅助变量
    isPad_ = (tilingData_.base.padD != 0 || tilingData_.base.padH != 0 || tilingData_.base.padW != 0 ||
              tilingData_.base.padDBack != 0 || tilingData_.base.padHBack != 0 || tilingData_.base.padWBack != 0);
    vlT2_ = 256 / sizeof(INDEX_T); // VReg 容量（以 INDEX_T 元素数计）
    vlT1_ = 256 / sizeof(T);       // VReg 容量（以 T 元素数计）
    argmaxBufferSize_ = tilingData_.base.argmaxBufferSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::PStart(int64_t index, int64_t pad,
                                                                                          int64_t kernel,
                                                                                          int64_t dilation,
                                                                                          int64_t stride)
{
    int64_t effK = (kernel - 1) * dilation + 1;
    if (index + pad < effK) {
        return 0;
    }
    return (index + pad - effK) / stride + 1;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::PEnd(int64_t index, int64_t pad,
                                                                                        int64_t stride,
                                                                                        int64_t pooledSize)
{
    int64_t pEnd = (index + pad) / stride + 1;
    return (pEnd < pooledSize) ? pEnd : pooledSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Forward()
{
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();

    ForwardBigKernel();
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Backward()
{
    BackwardScatter();
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitForwardStageBuffers()
{
    forwardBufPool_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
    int64_t mergeFloats = cDim_ > MERGE_BUF_MIN_FLOATS ? cDim_ : MERGE_BUF_MIN_FLOATS;
    forwardBufPool_.InitBuffer(maxValBufBigKernel_, static_cast<uint32_t>(mergeFloats * sizeof(float)));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    backwardBufPool_.InitBuffer(outputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(gradQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad()
{
    LocalTensor<T> gLocal = gradQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(wArgmaxActual_);
    extParams.blockLen = static_cast<uint32_t>(cDim_ * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = static_cast<uint32_t>((cOutputAligned_ - cDim_) * sizeof(T)) / platform::GetUbBlockSize();
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = static_cast<uint32_t>(dArgmaxActual_ * hArgmaxActual_);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wArgmax * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(wArgmaxActual_ * cOutputAligned_ * sizeof(T));
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dArgmax + dArgmaxActualStart_) * tilingData_.base.hArgmax +
                     hArgmaxActualStart_) *
                        tilingData_.base.wArgmax * cDim_ +
                    wArgmaxActualStart_ * cDim_ + cAxisGradOffset_;
    DataCopyPad<T>(gLocal, gradGm_[gmOff], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    PipeBarrier<PIPE_ALL>();
    gradQue_.template EnQue<T>(gLocal);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.template DeQue<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(wOutputActual_);
    extParams.blockLen = static_cast<uint32_t>(cDim_ * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = static_cast<uint32_t>((tilingData_.base.wOutput - wOutputActual_) * cDim_ * sizeof(T));
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = static_cast<uint32_t>(dOutputActual_ * hOutputActual_);
    loopParams.loop1SrcStride = static_cast<uint32_t>(wOutputActual_ * cOutputAligned_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dOutput + dAxisIndex_ * dOutputActual_) *
                         tilingData_.base.hOutput +
                     hAxisIndex_ * hOutputActual_) *
                        tilingData_.base.wOutput * cDim_ +
                    wAxisIndex_ * wOutputActual_ * cDim_ + cAxisGradOffset_;
    DataCopyPad(yGm_[gmOff], yLocal, extParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    PipeBarrier<PIPE_ALL>();
    outputQue_.template FreeTensor<T>(yLocal);
}

} // namespace MaxPool3DGradNDHWCNameSpace

#include "../../pool_3d_common/arch35/pool_big_kernel_utils.h"

namespace MaxPool3DGradNDHWCNameSpace {

constexpr AscendC::Reg::CastTrait ndhwcCastTraitValueToFloat = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

// ==================== ForwardBigKernel ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(0),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    PipeBarrier<PIPE_ALL>();

    for (int64_t nIdx = 0; nIdx < nOutputActual_; nIdx++) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; wIdx++) {
                    int64_t curKD = 0;
                    int64_t curKH = 0;
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(nIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                        continue;
                    }
                    int64_t bufferOffset = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ +
                                           wIdx;
                    bufferOffset = bufferOffset * cDim_;
                    if (curKD * curKH * curKW * cDim_ <= maxCount_) {
                        NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

// ==================== CalcKernelSize ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    const int64_t dOut = dArgmaxActualStart_ + dIdx;
    const int64_t hOut = hArgmaxActualStart_ + hIdx;
    const int64_t wOut = wArgmaxActualStart_ + wIdx;

    int64_t curOriginD = dOut * tilingData_.base.dStride - tilingData_.base.padD;
    int64_t curOriginH = hOut * tilingData_.base.hStride - tilingData_.base.padH;
    int64_t curOriginW = wOut * tilingData_.base.wStride - tilingData_.base.padW;
    curKD = tilingData_.base.dKernel;
    curKH = tilingData_.base.hKernel;
    curKW = tilingData_.base.wKernel;

    if (curOriginD < 0) {
        curKD += curOriginD;
        curOriginD = 0;
    }
    if (curOriginD + curKD > tilingData_.base.dOutput) {
        curKD = tilingData_.base.dOutput - curOriginD;
    }
    if (curOriginH < 0) {
        curKH += curOriginH;
        curOriginH = 0;
    }
    if (curOriginH + curKH > tilingData_.base.hOutput) {
        curKH = tilingData_.base.hOutput - curOriginH;
    }
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > tilingData_.base.wOutput) {
        curKW = tilingData_.base.wOutput - curOriginW;
    }

    curOriginIndex = curOriginD * tilingData_.base.hOutput * tilingData_.base.wOutput +
                     curOriginH * tilingData_.base.wOutput + curOriginW;
    const int64_t nOffset = (nAxisIndex_ * nOutputActual_ + nIdx) * tilingData_.base.dOutput *
                            tilingData_.base.hOutput * tilingData_.base.wOutput;
    curInOffset = nOffset + curOriginIndex;
    curInOffset = curInOffset * cDim_ + cAxisGradOffset_;
}

// ==================== CopyInMultiRows_3D ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInMultiRows_3D(int64_t offset,
                                                                                                   int64_t blockLen,
                                                                                                   int64_t blockCount,
                                                                                                   int64_t loopD)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cDim_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cDim_ * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = static_cast<uint32_t>(loopD);
    loopParams.loop1Size = static_cast<uint32_t>(blockCount);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(blockLen * cAlignedC * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_ *
                                                      sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(blockCount * blockLen * cAlignedC * sizeof(T));
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad<T>(xLocal, xGm_[offset], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    PipeBarrier<PIPE_ALL>();
    inputQue_.template EnQue<T>(xLocal);
}

// ==================== CopyInSingleRow_3D ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInSingleRow_3D(int64_t offset,
                                                                                                   int64_t blockLen)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cDim_ * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPad<T>(xLocal, xGm_[offset], extParams, padExtParams);
    PipeBarrier<PIPE_ALL>();
    inputQue_.template EnQue<T>(xLocal);
}

// ==================== NoSplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    CopyInMultiRows_3D(curInOffset, curKW, curKH, curKD);
    ComputeSingleArgmax<false>(curKW, curKH, curKD, curOriginIndex, argmaxOffset);
}

// ==================== SplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::SplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    InitMergeBuffer(argmaxOffset, curOriginIndex);
    if (curKW <= 0 || curKH <= 0 || curKD <= 0 || maxCount_ <= 0) {
        return;
    }
    const int64_t planeDhw = tilingData_.base.hOutput * tilingData_.base.wOutput;
    if (curKH * curKW * cDim_ <= maxCount_) {
        const int64_t dFactor = maxCount_ / (curKH * curKW * cDim_);
        const int64_t dLoops = (curKD + dFactor - 1) / dFactor;
        const int64_t dTail = curKD - (dLoops - 1) * dFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t dLoop = 0; dLoop < dLoops; ++dLoop) {
            const int64_t curdFactor = (dLoop == dLoops - 1) ? dTail : dFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curKH, curdFactor);
            ComputeSingleArgmax<true>(curKW, curKH, curdFactor, kernelOffset, argmaxOffset);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curdFactor * planeDhw * cDim_;
            kernelOffset += curdFactor * planeDhw;
        }
    } else if (curKW * cDim_ <= maxCount_) {
        const int64_t hFactor = maxCount_ / (curKW * cDim_);
        const int64_t hLoops = (curKH + hFactor - 1) / hFactor;
        const int64_t hTail = curKH - (hLoops - 1) * hFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
            const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curhFactor, 1);
            ComputeSingleArgmax<true>(curKW, curhFactor, 1, kernelOffset, argmaxOffset);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curhFactor * tilingData_.base.wOutput * cDim_;
            kernelOffset += curhFactor * tilingData_.base.wOutput;
        }
    } else {
        const int64_t wFactor = maxCount_ / cDim_;
        const int64_t wLoops = (curKW + wFactor - 1) / wFactor;
        const int64_t wTail = curKW - (wLoops - 1) * wFactor;
        for (int64_t hLoop = 0; hLoop < curKH; ++hLoop) {
            int64_t inputOffset = curInOffset + hLoop * tilingData_.base.wOutput * cDim_;
            int64_t kernelOffset = curOriginIndex + hLoop * tilingData_.base.wOutput;
            for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                const int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                CopyInSingleRow_3D(inputOffset, curFactor);
                ComputeSingleArgmax<true>(curFactor, 1, 1, kernelOffset, argmaxOffset);
                PipeBarrier<PIPE_ALL>();
                inputOffset += curFactor * cDim_;
                kernelOffset += curFactor;
            }
        }
    }
}

// ==================== InitMergeBuffer ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitMergeBuffer(int64_t argmaxOffset,
                                                                                                int64_t initIndex)
{
    (void)argmaxOffset;
    (void)initIndex;
    LocalTensor<float> maxValLocal = maxValBufBigKernel_.template Get<float>();
    __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    for (int64_t c0 = 0; c0 < cDim_; c0 += vlT1_) {
        int64_t vc = cDim_ - c0 < vlT1_ ? cDim_ - c0 : vlT1_;
        __VEC_SCOPE__
        {
            uint32_t maskCount = static_cast<uint32_t>(vc);
            Reg::MaskReg pregV = Reg::UpdateMask<float>(maskCount);
            Reg::RegTensor<float> negInfVal;
            Reg::Duplicate(negInfVal, negInf);
            Reg::StoreAlign<float>(maxValAddr + c0, negInfVal, pregV);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// ==================== ComputeSingleArgmax ====================
// NDHWC: lanes = C channels of one window element; kernel loop walks (d, h, w)
// with a strided LoadAlign over the staged window (row stride = curKW * C).

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
template <bool MERGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    LocalTensor<float> maxValLocal = maxValBufBigKernel_.template Get<float>();
    __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cDim_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    int64_t rowStride = curKW * cAlignedC;
    const int64_t planeStride = curKH * rowStride;
    for (int64_t c0 = 0; c0 < cDim_; c0 += vlT1_) {
        int64_t vc = cDim_ - c0 < vlT1_ ? cDim_ - c0 : vlT1_;
        __VEC_SCOPE__
        {
            uint32_t maskCount = static_cast<uint32_t>(vc);
            Reg::MaskReg maskF32 = Reg::UpdateMask<float>(maskCount);
            Reg::MaskReg maskAllU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<T> xReg;
            Reg::RegTensor<float> xF32Reg, maxF32Reg;
            Reg::RegTensor<int32_t> idxReg, candReg;
            Reg::MaskReg gtMask, neMask, updMask;
            Reg::Duplicate(maxF32Reg, AscendC::NumericLimits<float>::NegativeInfinity(), maskF32);
            Reg::Duplicate(idxReg, static_cast<int32_t>(curOriginIndex), maskF32);
            for (uint16_t d = 0; d < static_cast<uint16_t>(curKD); d++) {
                for (uint16_t h = 0; h < static_cast<uint16_t>(curKH); h++) {
                    for (uint16_t w = 0; w < static_cast<uint16_t>(curKW); w++) {
                        auto srcAddr = xLocalAddr + d * planeStride + h * rowStride + c0;
                        Reg::AddrReg offset = Reg::CreateAddrReg<T>(w, static_cast<uint32_t>(cAlignedC));
                        Reg::LoadAlign(xReg, srcAddr, offset);
                        Reg::Cast<float, T, ndhwcCastTraitValueToFloat>(xF32Reg, xReg, maskAllU32);
                        Reg::Compare<float, CMPMODE::GT>(gtMask, xF32Reg, maxF32Reg, maskF32);
                        Reg::Compare<float, CMPMODE::NE>(neMask, xF32Reg, xF32Reg, maskF32);
                        Reg::MaskOr(updMask, gtMask, neMask, maskF32);
                        Reg::Select(maxF32Reg, xF32Reg, maxF32Reg, updMask);
                        Reg::Duplicate(candReg,
                                       static_cast<int32_t>(curOriginIndex +
                                                            d * tilingData_.base.hOutput * tilingData_.base.wOutput +
                                                            h * tilingData_.base.wOutput + w));
                        Reg::Select(idxReg, candReg, idxReg, updMask);
                    }
                }
            }
            Reg::UnalignRegForStore u0;
            Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
            if constexpr (MERGE) {
                Reg::RegTensor<int32_t> lastIdxReg;
                Reg::UnalignRegForLoad ul0;
                __ubuf__ int32_t* lastIdxSrc = (__ubuf__ int32_t*)(argmaxAddr + argmaxOffset + c0);
                Reg::LoadUnAlignPre(ul0, lastIdxSrc);
                Reg::LoadUnAlign(lastIdxReg, ul0, lastIdxSrc, 1);
                Reg::RegTensor<float> lastValReg;
                Reg::LoadAlign(lastValReg, maxValAddr + c0);
                Reg::MaskReg selReg;
                Reg::Compare<float, CMPMODE::GT>(selReg, maxF32Reg, lastValReg, maskF32);
                Reg::Select(idxReg, idxReg, lastIdxReg, selReg);
                Reg::Select(maxF32Reg, maxF32Reg, lastValReg, selReg);
                Reg::StoreAlign(maxValAddr + c0, maxF32Reg, maskF32);
            }
            __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxOffset + c0);
            Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, static_cast<uint32_t>(vc));
            Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
        }
    }
    PipeBarrier<PIPE_ALL>();
    inputQue_.template FreeTensor<T>(xLocal);
}

} // namespace MaxPool3DGradNDHWCNameSpace

namespace MaxPool3DGradNDHWCNameSpace {

// ==================== 反向 Scatter 入口 ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardScatter()
{
    uint32_t calCount = static_cast<uint32_t>(static_cast<uint32_t>(tilingData_.base.outputBufferSize) /
                                              static_cast<uint32_t>(sizeof(float)));
    LocalTensor<float> yLocal = outputQue_.template AllocTensor<float>();
    Duplicate<float>(yLocal, 0.0f, calCount);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<T> gradLocal = gradQue_.template DeQue<T>();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ float* yAddr = (__local_mem__ float*)yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();

    BackwardCompute(yAddr, gradAddr, argmaxAddr);

    PipeBarrier<PIPE_ALL>();
    PipeBarrier<PIPE_ALL>();
    if constexpr (std::negation<std::is_same<T, float>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
        PipeBarrier<PIPE_ALL>();
    }
    outputQue_.template EnQue<T>(yLocal.ReinterpretCast<T>());
    gradQue_.template FreeTensor<T>(gradLocal);
}

// ==================== BackwardCompute ====================
// NDHWC unified dispatch: single variant that packs [concW windows][C] per register,
// escalating the W concurrency until one register is filled.

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BwdGatherAm(
    __ubuf__ INDEX_T* amBaseAddr, int32_t cCnt, uint32_t maskCount, Reg::RegTensor<int32_t>& amReg,
    Reg::RegTensor<int32_t>& cLaneReg)
{
    Reg::RegTensor<int32_t> laneIdxReg, cCntReg, segReg, segIncReg, amOffReg;
    Reg::MaskReg maskI32 = Reg::UpdateMask<int32_t>(maskCount);
    Reg::Arange(laneIdxReg, 0);
    Reg::Duplicate(cCntReg, cCnt, maskI32);
    Reg::Div(segReg, laneIdxReg, cCntReg, maskI32);
    Reg::Muls(segIncReg, segReg, cCnt, maskI32);
    Reg::Sub(cLaneReg, laneIdxReg, segIncReg, maskI32);
    Reg::Muls(amOffReg, segReg, cCnt, maskI32);
    Reg::Add(amOffReg, amOffReg, cLaneReg, maskI32);
    Reg::DataCopyGather(amReg, amBaseAddr, (Reg::RegTensor<uint32_t>&)amOffReg, maskI32);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BwdGatherGrad(
    __ubuf__ T* gradBaseAddr, int32_t cAligned, uint32_t maskCount, Reg::RegTensor<T>& gReg,
    Reg::RegTensor<float>& gF32Reg)
{
    Reg::RegTensor<int32_t> laneIdxReg, cCntReg, segReg, segIncReg, cLaneReg, gradOffReg;
    Reg::MaskReg mask = Reg::UpdateMask<T>(maskCount);
    Reg::MaskReg maskI32 = Reg::UpdateMask<int32_t>(maskCount);
    Reg::MaskReg maskAllU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Arange(laneIdxReg, 0);
    Reg::Duplicate(cCntReg, static_cast<int32_t>(cDim_), maskI32);
    Reg::Div(segReg, laneIdxReg, cCntReg, maskI32);
    Reg::Muls(segIncReg, segReg, static_cast<int32_t>(cDim_), maskI32);
    Reg::Sub(cLaneReg, laneIdxReg, segIncReg, maskI32);
    Reg::Muls(gradOffReg, segReg, cAligned, maskI32);
    Reg::Add(gradOffReg, gradOffReg, cLaneReg, maskI32);
    if constexpr (std::is_same<T, float>::value) {
        Reg::DataCopyGather(gReg, gradBaseAddr, (Reg::RegTensor<uint32_t>&)gradOffReg, mask);
    } else {
        Reg::RegTensor<uint16_t> offU16Reg;
        Reg::Cast<uint16_t, uint32_t, castTraitU32U16>(offU16Reg, (Reg::RegTensor<uint32_t>&)gradOffReg, maskAllU32);
        Reg::Pack(offU16Reg, (Reg::RegTensor<int32_t>&)offU16Reg);
        Reg::DataCopyGather(gReg, gradBaseAddr, offU16Reg, mask);
        Reg::UnPack((Reg::RegTensor<uint32_t>&)gReg, (Reg::RegTensor<uint16_t>&)gReg);
        Reg::Cast<float, T, ndhwcCastTraitValueToFloat>(gF32Reg, gReg, maskAllU32);
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BwdRebase(
    Reg::RegTensor<int32_t>& amReg, Reg::RegTensor<int32_t>& cLaneReg, int32_t flatBase, int32_t inHw, int32_t inW,
    int32_t yPlaneD, int32_t yPlaneHw, int32_t cAligned, uint32_t maskCount, Reg::RegTensor<int32_t>& offReg)
{
    Reg::RegTensor<int32_t> relReg, dTmp, hTmp, remReg, tmpReg, baseReg, constReg;
    Reg::MaskReg maskI32 = Reg::UpdateMask<int32_t>(maskCount);
    Reg::Duplicate(baseReg, flatBase, maskI32);
    Reg::Sub(relReg, amReg, baseReg, maskI32);
    Reg::Duplicate(constReg, inHw, maskI32);
    Reg::Div(dTmp, relReg, constReg, maskI32);
    Reg::Muls(tmpReg, dTmp, inHw, maskI32);
    Reg::Sub(remReg, relReg, tmpReg, maskI32);
    Reg::Duplicate(constReg, inW, maskI32);
    Reg::Div(hTmp, remReg, constReg, maskI32);
    Reg::Muls(tmpReg, hTmp, inW, maskI32);
    Reg::Sub(remReg, remReg, tmpReg, maskI32);
    Reg::Muls(tmpReg, dTmp, yPlaneD, maskI32);
    Reg::Duplicate(constReg, yPlaneHw, maskI32);
    Reg::Mul(hTmp, hTmp, constReg, maskI32);
    Reg::Muls(remReg, remReg, cAligned, maskI32);
    Reg::Add(offReg, remReg, hTmp, maskI32);
    Reg::Add(offReg, offReg, tmpReg, maskI32);
    Reg::Add(offReg, offReg, cLaneReg, maskI32);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BwdScatter(
    __ubuf__ float* yTileAddr, Reg::RegTensor<int32_t>& offReg, Reg::RegTensor<T>& gReg, Reg::RegTensor<float>& gF32Reg,
    uint32_t maskCount)
{
    Reg::RegTensor<float> accReg;
    Reg::RegTensor<int32_t> laneIdxReg;
    Reg::MaskReg maskF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(accReg, 1.0f, maskF32);
    Reg::Arange(laneIdxReg, 0);
    Reg::DataCopyScatter(yTileAddr, accReg, (Reg::RegTensor<uint32_t>&)laneIdxReg, maskF32);
}

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    int64_t cCnt = cDim_;
    const bool isOverlapK = (tilingData_.base.dKernel > tilingData_.base.dStride) ||
                            (tilingData_.base.hKernel > tilingData_.base.hStride) ||
                            (tilingData_.base.wKernel > tilingData_.base.wStride);
    int32_t concW32 = isOverlapK ? 1 : static_cast<int32_t>(vlT1_) / static_cast<int32_t>(cCnt);
    if (concW32 < 1) {
        concW32 = 1;
    }
    int64_t concW = concW32;
    int64_t yPlaneHw = wOutputActual_ * cOutputAligned_;
    int64_t yPlaneD = hOutputActual_ * yPlaneHw;
    int64_t inHw = tilingData_.base.hOutput * tilingData_.base.wOutput;
    int64_t inW = tilingData_.base.wOutput;
    int64_t flatBase = (dAxisIndex_ * dOutputActual_) * inHw + (hAxisIndex_ * hOutputActual_) * inW +
                       wAxisIndex_ * wOutputActual_;
    int32_t yTilePerN_ = static_cast<int32_t>(static_cast<uint32_t>(tilingData_.base.outputBufferSize) /
                                              static_cast<uint32_t>(sizeof(float)) /
                                              static_cast<uint32_t>(nOutputActual_));

    for (int32_t nIdx = 0; nIdx < static_cast<int32_t>(nOutputActual_); nIdx++) {
        for (int32_t dIdx = 0; dIdx < static_cast<int32_t>(dArgmaxActual_); dIdx++) {
            for (int32_t hIdx = 0; hIdx < static_cast<int32_t>(hArgmaxActual_); hIdx++) {
                for (int32_t wBase = 0; wBase < static_cast<int32_t>(wArgmaxActual_); wBase += concW) {
                    int32_t conc = static_cast<int32_t>(wArgmaxActual_ - wBase < concW ? wArgmaxActual_ - wBase :
                                                                                         concW);
                    uint32_t mk = static_cast<uint32_t>(conc * cCnt);
                    __VEC_SCOPE__
                    {
                        uint32_t maskCount = mk;
                        Reg::MaskReg mask = Reg::UpdateMask<T>(maskCount);
                        Reg::MaskReg maskI32 = Reg::UpdateMask<int32_t>(maskCount);
                        Reg::MaskReg maskF32 = Reg::UpdateMask<float>(maskCount);
                        Reg::MaskReg maskAllU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
                        Reg::RegTensor<int32_t> amReg, relReg, dTmp, hTmp, remReg, tmpReg, offReg;
                        Reg::RegTensor<int32_t> segReg, segIncReg, constReg;
                        Reg::RegTensor<int32_t> laneIdxReg;
                        Reg::RegTensor<T> gReg;
                        Reg::RegTensor<float> gF32Reg, accReg;
                        // lane -> (window index in batch, channel) decomposition
                        Reg::Arange(laneIdxReg, 0);
                        Reg::RegTensor<int32_t> cCntReg;
                        Reg::Duplicate(cCntReg, static_cast<int32_t>(cCnt), maskI32);
                        Reg::Div(segReg, laneIdxReg, cCntReg, maskI32);
                        Reg::Muls(segIncReg, segReg, static_cast<int32_t>(cCnt), maskI32);
                        Reg::RegTensor<int32_t> cLaneReg;
                        Reg::Sub(cLaneReg, laneIdxReg, segIncReg, maskI32);
                        // gather grads: grad tile offset = window * cAligned + channel
                        Reg::Muls(offReg, segReg, static_cast<int32_t>(cOutputAligned_), maskI32);
                        Reg::Add(offReg, offReg, cLaneReg, maskI32);
                        int64_t gradBase = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ *
                                               cOutputAligned_ +
                                           wBase * cOutputAligned_;
                        __ubuf__ T* gradBaseAddr = gradAddr + gradBase;
                        if constexpr (std::is_same<T, float>::value) {
                            Reg::DataCopyGather(gReg, gradBaseAddr, (Reg::RegTensor<uint32_t>&)offReg, mask);
                        } else {
                            Reg::RegTensor<uint16_t> offU16Reg;
                            Reg::Cast<uint16_t, uint32_t, castTraitU32U16>(offU16Reg, (Reg::RegTensor<uint32_t>&)offReg,
                                                                           maskAllU32);
                            Reg::Pack(offU16Reg, (Reg::RegTensor<int32_t>&)offU16Reg);
                            Reg::DataCopyGather(gReg, gradBaseAddr, offU16Reg, mask);
                            Reg::UnPack((Reg::RegTensor<uint32_t>&)gReg, (Reg::RegTensor<uint16_t>&)gReg);
                            Reg::Cast<float, T, ndhwcCastTraitValueToFloat>(gF32Reg, gReg, maskAllU32);
                        }
                        // gather argmax: packed layout window * cDim + channel
                        Reg::Muls(offReg, segReg, static_cast<int32_t>(cCnt), maskI32);
                        Reg::Add(offReg, offReg, cLaneReg, maskI32);
                        int64_t amBase = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ *
                                             cCnt +
                                         wBase * cCnt;
                        __ubuf__ INDEX_T* amBaseAddr = argmaxAddr + amBase;
                        Reg::DataCopyGather(amReg, amBaseAddr, (Reg::RegTensor<uint32_t>&)offReg, mask);
                        // rebase argmax to y-tile offset: d*yPlaneD + h*yPlaneHw + w*cAligned + cLane
                        Reg::RegTensor<int32_t> baseReg, inHwReg, inWReg, yDReg, yHReg;
                        Reg::Duplicate(baseReg, static_cast<int32_t>(flatBase), maskI32);
                        Reg::Sub(relReg, amReg, baseReg, maskI32);
                        Reg::RegTensor<int32_t> inHwDivReg;
                        Reg::Duplicate(inHwDivReg, static_cast<int32_t>(inHw), maskI32);
                        Reg::Div(dTmp, relReg, inHwDivReg, maskI32);
                        Reg::Duplicate(inHwReg, static_cast<int32_t>(inHw), maskI32);
                        Reg::Mul(tmpReg, dTmp, inHwReg, maskI32);
                        Reg::Sub(remReg, relReg, tmpReg, maskI32);
                        Reg::RegTensor<int32_t> inWDivReg;
                        Reg::Duplicate(inWDivReg, static_cast<int32_t>(inW), maskI32);
                        Reg::Div(hTmp, remReg, inWDivReg, maskI32);
                        Reg::Duplicate(inWReg, static_cast<int32_t>(inW), maskI32);
                        Reg::Mul(tmpReg, hTmp, inWReg, maskI32);
                        Reg::Sub(remReg, remReg, tmpReg, maskI32);
                        Reg::Duplicate(yDReg, static_cast<int32_t>(yPlaneD), maskI32);
                        Reg::Mul(tmpReg, dTmp, yDReg, maskI32);
                        Reg::Duplicate(yHReg, static_cast<int32_t>(yPlaneHw), maskI32);
                        Reg::RegTensor<int32_t> hOffReg;
                        Reg::Mul(hOffReg, hTmp, yHReg, maskI32);
                        Reg::RegTensor<int32_t> cAlignReg;
                        Reg::Duplicate(cAlignReg, static_cast<int32_t>(cOutputAligned_), maskI32);
                        Reg::Mul(offReg, remReg, cAlignReg, maskI32);
                        Reg::Add(offReg, offReg, hOffReg, maskI32);
                        Reg::Add(offReg, offReg, tmpReg, maskI32);
                        Reg::Add(offReg, offReg, cLaneReg, maskI32);
                        // accumulate: Gather + Add + Scatter into y tile
                        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                        __ubuf__ float* yTileAddr = yAddr + nIdx * yTilePerN_;
                        Reg::DataCopyGather(accReg, yTileAddr, (Reg::RegTensor<uint32_t>&)offReg, maskF32);
                        if constexpr (std::is_same<T, float>::value) {
                            Reg::Add(accReg, accReg, gReg, maskF32);
                        } else {
                            Reg::Add(accReg, accReg, gF32Reg, maskF32);
                        }
                        Reg::DataCopyScatter(yTileAddr, accReg, (Reg::RegTensor<uint32_t>&)offReg, maskF32);
                        __ubuf__ int32_t* dbgAddr = (__ubuf__ int32_t*)helpBuf_.Get<int32_t>().GetPhyAddr();
                        Reg::StoreAlign<int32_t>(dbgAddr, laneIdxReg, maskI32);
                        Reg::StoreAlign<int32_t>(dbgAddr + 32, cLaneReg, maskI32);
                        Reg::StoreAlign<int32_t>(dbgAddr + 64, amReg, maskI32);
                        Reg::StoreAlign<int32_t>(dbgAddr + 96, offReg, maskI32);
                    }
                }
            }
        }
    }
}

// ==================== 四级 Scatter 策略 ====================
// The unified BackwardCompute above already escalates W concurrency per register;
// the four entry points remain for interface compatibility and forward to it.

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
