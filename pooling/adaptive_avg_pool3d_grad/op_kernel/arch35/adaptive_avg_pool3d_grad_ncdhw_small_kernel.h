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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_impl.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_

#include <type_traits>
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;
using COMPUTE_TYPE = float;

template<typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

constexpr AscendC::MicroAPI::CastTrait castTraitI32TF32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait castTraitI64TF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait castTraitTF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR grad, GM_ADDR dx, TPipe& pipeIn,
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    __aicore__ inline void InitDxLocal(LocalTensor<COMPUTE_TYPE>& dxLocal);

    __aicore__ inline void TransposeB16(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);

    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void TransInput(LocalTensor<T>& gradLocal, LocalTensor<T>& gradTransLocal);

    __aicore__ inline void BuildLocalIndex(
        AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
        uint32_t vecBase,
        uint32_t baseOffset,
        uint32_t planeStride,
        uint32_t maskCount);

    __aicore__ inline void GatherCopyLocalUb2Reg(
        AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
        __local_mem__ COMPUTE_TYPE* localAddr,
        uint32_t maskCount);

    __aicore__ inline void ScatterCopyLocalReg2Ub(
        AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
        __local_mem__ COMPUTE_TYPE* localAddr,
        uint32_t maskCount);

    __aicore__ inline void LoadGradRowToReg(
        __local_mem__ T* gradTransAddr,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
        uint32_t rowBase,
        uint32_t ncBase,
        uint32_t maskCount);

    __aicore__ inline void ScaleGradRow(
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
        INDEX kernelSizeValue,
        uint32_t maskCount);

    __aicore__ inline void AccumulateOneKernelWindow(
        __local_mem__ COMPUTE_TYPE* dxAddr,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
        INDEX dSt, INDEX dEd,
        INDEX hSt, INDEX hEd,
        INDEX wSt, INDEX wEd,
        uint32_t ncBase,
        uint32_t maskCount);

    __aicore__ inline void ComputePerGrad(
        __local_mem__ T* gradTransAddr,
        __local_mem__ COMPUTE_TYPE* dxAddr);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> dxGm_;

    uint32_t blockIdx_ = 0;

    // ===== 按 tiling 语义解释 =====
    // input  = y_grad
    int64_t dInput_ = 1;
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;

    // output = x_grad
    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    // x_grad tile
    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;
    int64_t dOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    // host 语义：
    // outputBufferSize_ -> x_grad local fp32
    // gradBufferSize_   -> y_grad tile raw T
    // avgValueBufferSize_ 这里只保留字段，不单独用 queue
    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t avgValueBufferSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 当前 x_grad tile
    int64_t dOutputStart_ = 0;
    int64_t hOutputStart_ = 0;
    int64_t wOutputStart_ = 0;
    int64_t dOutputEnd_ = 0;
    int64_t hOutputEnd_ = 0;
    int64_t wOutputEnd_ = 0;

    // 由 x_grad tile 反推得到需要搬入的 y_grad tile
    int64_t dInputStart_ = 0;
    int64_t hInputStart_ = 0;
    int64_t wInputStart_ = 0;
    int64_t dInputEnd_ = 0;
    int64_t hInputEnd_ = 0;
    int64_t wInputEnd_ = 0;

    int64_t dInputActual_ = 0;
    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;
    int64_t wInputAligned_ = 0;

    // grad tile plane / dx tile plane
    int64_t gradPlaneSizeAligned_ = 0;
    int64_t dxPlaneSizeAligned_ = 0;

    uint32_t ubBlockSize_ = 0;
    uint32_t ubAlignNum_ = 0;

    // 计算时按 float VL 做向量并行
    uint32_t computeOneVl_ = 0;
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    // tiling 语义不改
    dInput_ = tilingData.dInput;
    hInput_ = tilingData.hInput;
    wInput_ = tilingData.wInput;

    dOutput_ = tilingData.dOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;

    dOutputInner_ = tilingData.dOutputInner;
    dOutputTail_ = tilingData.dOutputTail;
    dOutputOuter_ = tilingData.dOutputOuter;

    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;

    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;

    normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
    usedCoreNum_ = tilingData.usedCoreNum;

    outputBufferSize_ = tilingData.outputBufferSize;
    gradBufferSize_ = tilingData.gradBufferSize;
    avgValueBufferSize_ = tilingData.avgValueBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR grad, GM_ADDR dx, TPipe& pipeIn,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    blockIdx_ = GetBlockIdx();
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);
    computeOneVl_ = platform::GetVRegSize() / sizeof(COMPUTE_TYPE);

    curCoreProcessNum_ =
        (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    dxGm_.SetGlobalBuffer((__gm__ T*)dx);

    pipe_ = pipeIn;

    // gradQue_: 两块 buffer，先存 raw grad，再复用另一块做 packed transpose grad
    // outputQue_: x_grad fp32 accumulate buffer
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = (highAxisIndex_ == (highAxisOuter_ - 1)) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = (dAxisIndex_ == (dOutputOuter_ - 1)) ? dOutputTail_ : dOutputInner_;

    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = (hAxisIndex_ == (hOutputOuter_ - 1)) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = (wAxisIndex_ == (wOutputOuter_ - 1)) ? wOutputTail_ : wOutputInner_;

    // 当前负责的 x_grad tile
    dOutputStart_ = dAxisIndex_ * dOutputInner_;
    hOutputStart_ = hAxisIndex_ * hOutputInner_;
    wOutputStart_ = wAxisIndex_ * wOutputInner_;

    dOutputEnd_ = dOutputStart_ + dOutputActual_;
    hOutputEnd_ = hOutputStart_ + hOutputActual_;
    wOutputEnd_ = wOutputStart_ + wOutputActual_;

    // 反推需要搬入的 y_grad tile
    dInputStart_ = GetStartFromOutputInputSize<int64_t>(dOutputStart_, dInput_, dOutput_);
    hInputStart_ = GetStartFromOutputInputSize<int64_t>(hOutputStart_, hInput_, hOutput_);
    wInputStart_ = GetStartFromOutputInputSize<int64_t>(wOutputStart_, wInput_, wOutput_);

    dInputEnd_ = GetEndFromOutputInputSize<int64_t>(dOutputEnd_ - 1, dInput_, dOutput_);
    hInputEnd_ = GetEndFromOutputInputSize<int64_t>(hOutputEnd_ - 1, hInput_, hOutput_);
    wInputEnd_ = GetEndFromOutputInputSize<int64_t>(wOutputEnd_ - 1, wInput_, wOutput_);

    dInputActual_ = dInputEnd_ - dInputStart_;
    hInputActual_ = hInputEnd_ - hInputStart_;
    wInputActual_ = wInputEnd_ - wInputStart_;

    // raw grad tile 的 W 对齐
    wInputAligned_ = CeilAlign(
        static_cast<uint64_t>(wInputActual_),
        static_cast<uint64_t>(ubAlignNum_));

    // dxLocal 的 W 对齐
    wOutputAligned_ = CeilAlign(
        static_cast<uint64_t>(wOutputActual_),
        static_cast<uint64_t>(ubAlignNum_));

    gradPlaneSizeAligned_ = dInputActual_ * hInputActual_ * wInputAligned_;
    dxPlaneSizeAligned_ = dOutputActual_ * hOutputActual_ * wOutputAligned_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();

    int64_t gradPlaneSize = dInput_ * hInput_ * wInput_;
    int64_t gradGmOffset =
        highAxisIndex_ * highAxisInner_ * gradPlaneSize +
        dInputStart_ * hInput_ * wInput_ +
        hInputStart_ * wInput_ +
        wInputStart_;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hInputActual_),
        static_cast<uint32_t>(wInputActual_ * sizeof(T)),
        static_cast<uint32_t>((wInput_ - wInputActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dInputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hInput_ * wInput_ * sizeof(T);
    loopModeParams.loop2SrcStride = dInput_ * hInput_ * wInput_ * sizeof(T);
    loopModeParams.loop1DstStride = hInputActual_ * wInputAligned_ * sizeof(T);
    loopModeParams.loop2DstStride = dInputActual_ * hInputActual_ * wInputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::InitDxLocal(
    LocalTensor<COMPUTE_TYPE>& dxLocal)
{
    int64_t dxCount = highAxisActual_ * dxPlaneSizeAligned_;
    Duplicate(dxLocal, static_cast<COMPUTE_TYPE>(0), dxCount);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < static_cast<int32_t>(TRANS_ADDR_LEN); i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < static_cast<int32_t>(TRANS_ADDR_LEN); i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(I);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < static_cast<int32_t>(TRANS_ADDR_LEN); i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < static_cast<int32_t>(TRANS_LEN_B32); i++) {
            dstList[i * 2] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < static_cast<int32_t>(TRANS_ADDR_LEN); i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < static_cast<int32_t>(TRANS_LEN_B32); i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput(
    LocalTensor<T>& gradLocal, LocalTensor<T>& gradTransLocal)
{
    // source layout: [NC][gradPlane]
    // target layout: packed [chunk][gradPlane][chunkWidth]
    // full chunk width = computeOneVl_
    // tail chunk width = tailChunk
    uint32_t fullChunk = static_cast<uint32_t>(highAxisActual_ / computeOneVl_);
    uint32_t tailChunk = static_cast<uint32_t>(highAxisActual_ % computeOneVl_);

    // 1) full chunk 直接用 5HD transpose
    for (uint32_t chunkIdx = 0; chunkIdx < fullChunk; ++chunkIdx) {
        uint32_t srcOffset = chunkIdx * computeOneVl_ * static_cast<uint32_t>(gradPlaneSizeAligned_);
        uint32_t dstOffset = chunkIdx * computeOneVl_ * static_cast<uint32_t>(gradPlaneSizeAligned_);

        if constexpr (IsSameType<T, float>::value) {
            TransposeB32<T>(
                gradTransLocal[dstOffset],
                gradLocal[srcOffset],
                computeOneVl_,
                static_cast<uint32_t>(gradPlaneSizeAligned_));
        } else {
            TransposeB16(
                gradTransLocal[dstOffset],
                gradLocal[srcOffset],
                computeOneVl_,
                static_cast<uint32_t>(gradPlaneSizeAligned_));
        }
    }

    // 2) tail chunk 手工按 packed layout 搬
    // packed tail stride = tailChunk，而不是 computeOneVl_
    if (tailChunk > 0) {
        __local_mem__ T* srcAddr = reinterpret_cast<__local_mem__ T*>(gradLocal.GetPhyAddr());
        __local_mem__ T* dstAddr = reinterpret_cast<__local_mem__ T*>(gradTransLocal.GetPhyAddr());

        uint32_t tailSrcBase = fullChunk * computeOneVl_ * static_cast<uint32_t>(gradPlaneSizeAligned_);
        uint32_t tailDstBase = fullChunk * computeOneVl_ * static_cast<uint32_t>(gradPlaneSizeAligned_);

        for (uint32_t row = 0; row < static_cast<uint32_t>(gradPlaneSizeAligned_); ++row) {
            for (uint32_t i = 0; i < tailChunk; ++i) {
                dstAddr[tailDstBase + row * tailChunk + i] =
                    srcAddr[tailSrcBase + i * static_cast<uint32_t>(gradPlaneSizeAligned_) + row];
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::BuildLocalIndex(
    AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
    uint32_t vecBase,
    uint32_t baseOffset,
    uint32_t planeStride,
    uint32_t maskCount)
{
    __VEC_SCOPE__ {
        AscendC::MicroAPI::MaskReg pregI32 =
            AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);

        AscendC::MicroAPI::Arange(localIdx, static_cast<int32_t>(vecBase));

        AscendC::MicroAPI::RegTensor<int32_t> strideReg;
        AscendC::MicroAPI::Duplicate(strideReg, static_cast<int32_t>(planeStride));
        AscendC::MicroAPI::Mul(localIdx, localIdx, strideReg, pregI32);
        AscendC::MicroAPI::Adds(localIdx, localIdx, static_cast<int32_t>(baseOffset), pregI32);
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GatherCopyLocalUb2Reg(
    AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
    __local_mem__ COMPUTE_TYPE* localAddr,
    uint32_t maskCount)
{
    AscendC::MicroAPI::MaskReg pregU32 =
        AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
    AscendC::MicroAPI::DataCopyGather(
        valueReg,
        localAddr,
        reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t>&>(localIdx),
        pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScatterCopyLocalReg2Ub(
    AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
    __local_mem__ COMPUTE_TYPE* localAddr,
    uint32_t maskCount)
{
    AscendC::MicroAPI::MaskReg pregU32 =
        AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
    AscendC::MicroAPI::DataCopyScatter(
        localAddr,
        valueReg,
        reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t>&>(localIdx),
        pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::LoadGradRowToReg(
    __local_mem__ T* gradTransAddr,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
    uint32_t rowBase,
    uint32_t ncBase,
    uint32_t maskCount)
{
    uint32_t fullChunkWidth = computeOneVl_;
    uint32_t fullChunkNum = static_cast<uint32_t>(highAxisActual_ / computeOneVl_);
    uint32_t tailChunk = static_cast<uint32_t>(highAxisActual_ % computeOneVl_);

    uint32_t srcOffset = 0;
    uint32_t chunkWidth = 0;

    if (ncBase < fullChunkNum * fullChunkWidth) {
        uint32_t chunkIdx = ncBase / fullChunkWidth;
        uint32_t laneBase = ncBase % fullChunkWidth;
        chunkWidth = fullChunkWidth;
        srcOffset =
            chunkIdx * fullChunkWidth * static_cast<uint32_t>(gradPlaneSizeAligned_) +
            rowBase * chunkWidth +
            laneBase;
    } else {
        uint32_t laneBase = ncBase - fullChunkNum * fullChunkWidth;
        chunkWidth = tailChunk;
        srcOffset =
            fullChunkNum * fullChunkWidth * static_cast<uint32_t>(gradPlaneSizeAligned_) +
            rowBase * chunkWidth +
            laneBase;
    }

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<int32_t> gradIdx;
        BuildLocalIndex(gradIdx, 0, srcOffset, 1, maskCount);

        AscendC::MicroAPI::MaskReg pregU32 =
            AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);

        if constexpr (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
            AscendC::MicroAPI::RegTensor<T> gradRowRegT;
            AscendC::MicroAPI::DataCopyGather(
                gradRowRegT,
                gradTransAddr,
                reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t>&>(gradIdx),
                pregU32);

            AscendC::MicroAPI::MaskReg allMask =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::Cast<COMPUTE_TYPE, T, castTraitTF32>(
                gradRowValue,
                gradRowRegT,
                allMask);
        } else {
            AscendC::MicroAPI::DataCopyGather(
                gradRowValue,
                reinterpret_cast<__local_mem__ COMPUTE_TYPE*>(gradTransAddr),
                reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t>&>(gradIdx),
                pregU32);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScaleGradRow(
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
    INDEX kernelSizeValue,
    uint32_t maskCount)
{
    __VEC_SCOPE__ {
        AscendC::MicroAPI::MaskReg pregU32 =
            AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);

        if constexpr (std::is_same<INDEX, int64_t>::value) {
            AscendC::MicroAPI::RegTensor<INDEX> kernelSize;
            AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> kernelSizeF32;
            AscendC::MicroAPI::MaskReg allMask =
                AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();

            AscendC::MicroAPI::Duplicate(kernelSize, kernelSizeValue);
            AscendC::MicroAPI::Cast<COMPUTE_TYPE, INDEX, castTraitI64TF32>(
                kernelSizeF32, kernelSize, allMask);
            AscendC::MicroAPI::Div(gradRowValue, gradRowValue, kernelSizeF32, pregU32);
        } else {
            AscendC::MicroAPI::RegTensor<INDEX> kernelSize;
            AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> kernelSizeF32;

            AscendC::MicroAPI::Duplicate(kernelSize, kernelSizeValue);
            AscendC::MicroAPI::Cast<COMPUTE_TYPE, INDEX, castTraitI32TF32>(
                kernelSizeF32, kernelSize, pregU32);
            AscendC::MicroAPI::Div(gradRowValue, gradRowValue, kernelSizeF32, pregU32);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::AccumulateOneKernelWindow(
    __local_mem__ COMPUTE_TYPE* dxAddr,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
    INDEX dSt, INDEX dEd,
    INDEX hSt, INDEX hEd,
    INDEX wSt, INDEX wEd,
    uint32_t ncBase,
    uint32_t maskCount)
{
    // 只更新当前 x_grad tile 和 kernel window 的交集
    INDEX dTileSt = static_cast<INDEX>(dOutputStart_);
    INDEX dTileEd = static_cast<INDEX>(dOutputEnd_);
    INDEX hTileSt = static_cast<INDEX>(hOutputStart_);
    INDEX hTileEd = static_cast<INDEX>(hOutputEnd_);
    INDEX wTileSt = static_cast<INDEX>(wOutputStart_);
    INDEX wTileEd = static_cast<INDEX>(wOutputEnd_);

    INDEX dAccSt = dSt > dTileSt ? dSt : dTileSt;
    INDEX dAccEd = dEd < dTileEd ? dEd : dTileEd;
    INDEX hAccSt = hSt > hTileSt ? hSt : hTileSt;
    INDEX hAccEd = hEd < hTileEd ? hEd : hTileEd;
    INDEX wAccSt = wSt > wTileSt ? wSt : wTileSt;
    INDEX wAccEd = wEd < wTileEd ? wEd : wTileEd;

    if (dAccSt >= dAccEd || hAccSt >= hAccEd || wAccSt >= wAccEd) {
        return;
    }

    uint32_t planeStride = static_cast<uint32_t>(dxPlaneSizeAligned_);

    for (INDEX id = dAccSt; id < dAccEd; ++id) {
        INDEX localD = id - static_cast<INDEX>(dOutputStart_);
        for (INDEX ih = hAccSt; ih < hAccEd; ++ih) {
            INDEX localH = ih - static_cast<INDEX>(hOutputStart_);
            for (INDEX iw = wAccSt; iw < wAccEd; ++iw) {
                INDEX localW = iw - static_cast<INDEX>(wOutputStart_);
                uint32_t baseOffset = static_cast<uint32_t>(
                    localD * (hOutputActual_ * wOutputAligned_) +
                    localH * wOutputAligned_ +
                    localW);

                __VEC_SCOPE__ {
                    AscendC::MicroAPI::RegTensor<int32_t> localIdx;
                    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> dxValue;
                    AscendC::MicroAPI::MaskReg pregU32 =
                        AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);

                    BuildLocalIndex(localIdx, ncBase, baseOffset, planeStride, maskCount);
                    GatherCopyLocalUb2Reg(localIdx, dxValue, dxAddr, maskCount);
                    AscendC::MicroAPI::Add(dxValue, dxValue, gradRowValue, pregU32);
                    ScatterCopyLocalReg2Ub(localIdx, dxValue, dxAddr, maskCount);

                    AscendC::MicroAPI::LocalMemBar<
                        MicroAPI::MemType::VEC_STORE,
                        MicroAPI::MemType::VEC_LOAD>();
                }
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ComputePerGrad(
    __local_mem__ T* gradTransAddr,
    __local_mem__ COMPUTE_TYPE* dxAddr)
{
    // 遍历已搬入的 y_grad tile
    for (int64_t od = 0; od < dInputActual_; ++od) {
        INDEX odGlobal = static_cast<INDEX>(dInputStart_ + od);
        INDEX dSt = GetStartFromOutputInputSize<INDEX>(
            odGlobal, static_cast<INDEX>(dOutput_), static_cast<INDEX>(dInput_));
        INDEX dEd = GetEndFromOutputInputSize<INDEX>(
            odGlobal, static_cast<INDEX>(dOutput_), static_cast<INDEX>(dInput_));

        for (int64_t oh = 0; oh < hInputActual_; ++oh) {
            INDEX ohGlobal = static_cast<INDEX>(hInputStart_ + oh);
            INDEX hSt = GetStartFromOutputInputSize<INDEX>(
                ohGlobal, static_cast<INDEX>(hOutput_), static_cast<INDEX>(hInput_));
            INDEX hEd = GetEndFromOutputInputSize<INDEX>(
                ohGlobal, static_cast<INDEX>(hOutput_), static_cast<INDEX>(hInput_));

            for (int64_t ow = 0; ow < wInputActual_; ++ow) {
                INDEX owGlobal = static_cast<INDEX>(wInputStart_ + ow);
                INDEX wSt = GetStartFromOutputInputSize<INDEX>(
                    owGlobal, static_cast<INDEX>(wOutput_), static_cast<INDEX>(wInput_));
                INDEX wEd = GetEndFromOutputInputSize<INDEX>(
                    owGlobal, static_cast<INDEX>(wOutput_), static_cast<INDEX>(wInput_));

                INDEX kernelSizeValue =
                    (dEd - dSt) * (hEd - hSt) * (wEd - wSt);

                uint32_t rowBase = static_cast<uint32_t>(
                    (od * hInputActual_ + oh) * wInputAligned_ + ow);

                for (uint32_t ncBase = 0;
                     ncBase < static_cast<uint32_t>(highAxisActual_);
                     ncBase += computeOneVl_) {
                    uint32_t remain =
                        static_cast<uint32_t>(highAxisActual_) - ncBase;
                    uint32_t maskCount =
                        remain > computeOneVl_ ? computeOneVl_ : remain;

                    __VEC_SCOPE__ {
                        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> gradRowValue;
                        LoadGradRowToReg(gradTransAddr, gradRowValue, rowBase, ncBase, maskCount);
                        ScaleGradRow(gradRowValue, kernelSizeValue, maskCount);
                        AccumulateOneKernelWindow(
                            dxAddr,
                            gradRowValue,
                            dSt, dEd, hSt, hEd, wSt, wEd,
                            ncBase,
                            maskCount);
                    }
                }
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    // 1) 取 raw grad
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();

    // 2) 用 gradQue_ 的另一块 buffer 做 packed-transpose grad
    LocalTensor<T> gradTransLocal = gradQue_.AllocTensor<T>();
    TransInput(gradLocal, gradTransLocal);
    gradQue_.FreeTensor(gradLocal);

    // 3) 分配 dxLocal(fp32)
    LocalTensor<COMPUTE_TYPE> dxLocal = outputQue_.AllocTensor<COMPUTE_TYPE>();
    InitDxLocal(dxLocal);

    __local_mem__ T* gradTransAddr =
        reinterpret_cast<__local_mem__ T*>(gradTransLocal.GetPhyAddr());
    __local_mem__ COMPUTE_TYPE* dxAddr =
        reinterpret_cast<__local_mem__ COMPUTE_TYPE*>(dxLocal.GetPhyAddr());

    // 4) 计算
    ComputePerGrad(gradTransAddr, dxAddr);

    // 5) 若原 dtype 不是 float，则回 cast
    int64_t dxCount = highAxisActual_ * dxPlaneSizeAligned_;
    if constexpr (!std::is_same<T, COMPUTE_TYPE>::value) {
        Cast(dxLocal.ReinterpretCast<T>(), dxLocal, RoundMode::CAST_RINT, dxCount);
    }

    // 6) 入 output queue，释放 gradTrans
    outputQue_.EnQue(dxLocal);
    gradQue_.FreeTensor(gradTransLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> dxLocal = outputQue_.DeQue<T>();

    int64_t dxPlaneSize = dOutput_ * hOutput_ * wOutput_;
    int64_t dxGmOffset =
        highAxisIndex_ * highAxisInner_ * dxPlaneSize +
        dOutputStart_ * hOutput_ * wOutput_ +
        hOutputStart_ * wOutput_ +
        wOutputStart_;

    DataCopyExtParams copyOutParam = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dOutputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParams.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParams.loop1DstStride = hOutput_ * wOutput_ * sizeof(T);
    loopModeParams.loop2DstStride = dOutput_ * hOutput_ * wOutput_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(dxGm_[dxGmOffset], dxLocal, copyOutParam);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(dxLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

}  // namespace AdaptiveAvgPool3dGradOp
#endif