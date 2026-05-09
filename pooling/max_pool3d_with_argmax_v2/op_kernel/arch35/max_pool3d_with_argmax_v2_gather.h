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
 * \file max_pool3d_with_argmax_v2_gather_kernel.h
 * \brief
 */
#ifndef MAX_POOL_3D_WITH_ARGMAX_V2_LOW_BIT_WIDTH_H_
#define MAX_POOL_3D_WITH_ARGMAX_V2_LOW_BIT_WIDTH_H_
#include "max_pool3d_with_argmax_v2_base.h"
#include "max_pool3d_with_argmax_v2_tiling_struct.h"
namespace MaxPool3DWithArgmaxV2GatherNameSpace {
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t HELPER_BUFFER_SIZE = 1024;
constexpr int64_t THREE_DIM = 3;
constexpr int64_t RATIO = 2;
constexpr uint16_t B32 = 4;
static constexpr AscendC::MicroAPI::CastTrait castTrait = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
template <
    typename T1, typename T2, const uint32_t IS_PAD = 1, typename UB_INDEXT = int16_t, typename CAL_INDEXT = int32_t>
class MaxPool3DWithArgmaxV2GatherKernel {
public:
    __aicore__ inline MaxPool3DWithArgmaxV2GatherKernel(
        TPipe& pipeIn, const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2GatherTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessEachLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();
    __aicore__ inline void DupBufferNegInf(__local_mem__ T1* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail);
    __aicore__ inline void CopyToCalcBuffer(
        __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr, uint16_t batch, uint16_t deps, uint16_t rows,
        uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcDepStride,
        uint32_t srcRowStride, uint32_t dstBatchStride, uint32_t dstDepStride, uint32_t dstRowStride,
        uint32_t dstDepOffset, uint32_t dstRowOffset, uint32_t dstColOffset);
    __aicore__ inline void DupAndCopyToCalcBuffer(__local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr);
    __aicore__ inline void ComputeBaseIndex(
        MicroAPI::RegTensor<UB_INDEXT>& srcReg, uint32_t wStrideOffset, uint32_t hInputActualPad, int32_t ncInputOffset,
        MicroAPI::RegTensor<UB_INDEXT>& t1Reg, MicroAPI::RegTensor<UB_INDEXT>& divResultReg,
        MicroAPI::RegTensor<UB_INDEXT>& wIndexRegUnpack);
    __aicore__ inline void ConvertIndexWithoutPadAlignNew(
        MicroAPI::RegTensor<CAL_INDEXT>& t1Reg, MicroAPI::RegTensor<CAL_INDEXT>& divResultReg,
        MicroAPI::RegTensor<CAL_INDEXT>& wIndexRegUnpack, int32_t left, int32_t wInput, int32_t hIndexBase,
        int32_t hInput, int32_t dIndexBase, MicroAPI::RegTensor<CAL_INDEXT>& dstReg);
    __aicore__ inline void ConvertIndexWithoutPadAlignNc(
        MicroAPI::RegTensor<UB_INDEXT>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, int32_t left,
        int32_t wInput, int32_t hIndexBase, int32_t hInput, int32_t dIndexBase, MicroAPI::RegTensor<UB_INDEXT>& dstReg,
        int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize);
    __aicore__ inline void ConvertIndexWithoutPadAlignEasy(
        MicroAPI::RegTensor<UB_INDEXT>& srcReg, UB_INDEXT wStrideOffset, int32_t hInputActualPad, int32_t left,
        int32_t wInput, int32_t hIndexBase, int32_t hInput, int32_t dIndexBase, MicroAPI::RegTensor<UB_INDEXT>& dstReg,
        UB_INDEXT ncInputOffset);
    __aicore__ inline void ProcessW(
        __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, UB_INDEXT hOffset, uint16_t wStrideOffset,
        uint16_t hInputActualPad, MicroAPI::RegTensor<UB_INDEXT>& indexReg, uint16_t dKernel, uint16_t hKernel,
        uint16_t wKernel, uint16_t repeatElem, UB_INDEXT outputOffset, MicroAPI::RegTensor<UB_INDEXT>& maxIndexReg,
        uint16_t dDilation, uint16_t hDilation, uint16_t wDilation);
    __aicore__ inline void ComputeV2Parts(uint16_t totalElem, uint16_t v2Part[4]);
    __aicore__ inline void WriteCalToT2(
        MicroAPI::RegTensor<CAL_INDEXT>& reg, __local_mem__ T2*& addr, const uint16_t v2Part[4], uint16_t cnt,
        MicroAPI::UnalignReg& u1);
    __aicore__ inline void WriteUbToT2(
        MicroAPI::RegTensor<UB_INDEXT>& reg, __local_mem__ T2*& addr, const uint16_t v2Part[4], uint16_t cnt,
        MicroAPI::UnalignReg& u1);
    __aicore__ inline void ConvertAndWriteArgmax(
        MicroAPI::RegTensor<UB_INDEXT>& t1Reg, MicroAPI::RegTensor<UB_INDEXT>& divResultReg,
        MicroAPI::RegTensor<UB_INDEXT>& wIndexRegUnpack, int32_t left, int32_t wInput, int32_t hIndexBase,
        int32_t hInput, int32_t dIndexBase, __local_mem__ T2*& argmaxAddrLocal, const uint16_t v2Part[4], uint16_t cnt,
        MicroAPI::UnalignReg& u1);
    __aicore__ inline void SingleRowGatherNew(
        __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void MultiRowGatherNew(
        __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void MultiDepGatherNew(
        __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void MultiNcGatherNew(
        __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr);

private:
    TPipe& pipe_;
    const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2GatherTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> maxValueQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;
    TBuf<TPosition::VECCALC> inputCalcBuff_;
    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> yGm_;
    GlobalTensor<T2> argmaxGm_;
    uint32_t blockIdx_ = 0;
    int64_t highAxisActual_ = 0, dOutputReal_ = 0, hOutputReal_ = 0, wOutputReal_ = 0;
    int64_t curCoreProcessNum_ = 0;
    int64_t dInputActualPad_ = 0, hInputActualPad_ = 0, wInputActualPad_ = 0, wInputActualAlignedPad_ = 0;
    int64_t frontOffsetToInputFront_ = 0, backOffsetToInputBack_ = 0;
    int64_t leftOffsetToInputLeft_ = 0, rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0, downOffsetToInputDown_ = 0;
    int64_t highAxisIndex_ = 0, dAxisIndex_ = 0, hAxisIndex_ = 0, wAxisIndex_ = 0;
    int64_t highInputOffset_ = 0, dInputOffset_ = 0, hInputOffset_ = 0, wInputOffset_ = 0;
    int64_t dInputActualNoPad_ = 0, hInputActualNoPad_ = 0, wInputActualNoPad_ = 0;
    int64_t wOutputActualAligned_ = 0;
    constexpr static int32_t blockSize_ = platform::GetUbBlockSize();
    constexpr static int64_t maxDataNumOneBlock_ =
        blockSize_ / sizeof(T1) >= blockSize_ / sizeof(T2) ? blockSize_ / sizeof(T1) : blockSize_ / sizeof(T2);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
    constexpr static uint16_t vlT1_ = platform::GetVRegSize() / sizeof(T1);
};

// ============================================================================
// Implementation
// ============================================================================

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.usedCoreNum)
        return;
    curCoreProcessNum_ =
        (blockIdx_ + 1 == tilingData_.usedCoreNum) ? tilingData_.tailCoreProcessNum : tilingData_.normalCoreProcessNum;
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    if constexpr (IS_PAD == 1) {
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    }
    pipe_.InitBuffer(maxValueQue_, BUFFER_NUM, tilingData_.maxValueBufferSize);
    pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum)
        return;
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessEachLoop();
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ScalarCompute(
    int64_t loopNum)
{
    int64_t d_h_w_outer = tilingData_.dOutputOuter * tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    int64_t h_w_outer = tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    int64_t w_outer = tilingData_.wOutputOuter;
    int64_t baseBlockIdx = blockIdx_ * tilingData_.normalCoreProcessNum + loopNum;
    highAxisIndex_ = baseBlockIdx / d_h_w_outer;
    highAxisActual_ =
        highAxisIndex_ == (tilingData_.highAxisOuter - 1) ? tilingData_.highAxisTail : tilingData_.highAxisInner;
    int64_t base_mod_dhw = baseBlockIdx - d_h_w_outer * (baseBlockIdx / d_h_w_outer);
    dAxisIndex_ = base_mod_dhw / h_w_outer;
    dOutputReal_ = dAxisIndex_ == (tilingData_.dOutputOuter - 1) ? tilingData_.dOutputTail : tilingData_.dOutputInner;
    int64_t tempTail = baseBlockIdx - h_w_outer * (baseBlockIdx / h_w_outer);
    hAxisIndex_ = tempTail / w_outer;
    hOutputReal_ = hAxisIndex_ == (tilingData_.hOutputOuter - 1) ? tilingData_.hOutputTail : tilingData_.hOutputInner;
    wAxisIndex_ = tempTail - w_outer * (tempTail / w_outer);
    wOutputReal_ = wAxisIndex_ == (tilingData_.wOutputOuter - 1) ? tilingData_.wOutputTail : tilingData_.wOutputInner;
    wOutputActualAligned_ = CeilDivision(wOutputReal_, maxDataNumOneBlock_) * maxDataNumOneBlock_;
    dInputActualPad_ = (dOutputReal_ - 1) * tilingData_.dStride + (tilingData_.dKernel - 1) * tilingData_.dDilation + 1;
    hInputActualPad_ = (hOutputReal_ - 1) * tilingData_.hStride + (tilingData_.hKernel - 1) * tilingData_.hDilation + 1;
    wInputActualPad_ = (wOutputReal_ - 1) * tilingData_.wStride + (tilingData_.wKernel - 1) * tilingData_.wDilation + 1;
    wInputActualAlignedPad_ = CeilDivision(wInputActualPad_, blockSize_ / sizeof(T1)) * (blockSize_ / sizeof(T1));
    int64_t inputPlaneSize = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput;
    highInputOffset_ = highAxisIndex_ * tilingData_.highAxisInner * inputPlaneSize;
    dInputOffset_ =
        dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride * tilingData_.hInput * tilingData_.wInput;
    hInputOffset_ = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride * tilingData_.wInput;
    wInputOffset_ = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride;
    if constexpr (IS_PAD == 1) {
        int64_t tRel = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padTop;
        int64_t dRel = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride +
                       (hOutputReal_ - 1) * tilingData_.hStride + tilingData_.hKernel - tilingData_.hInput -
                       tilingData_.padTop;
        int64_t lRel = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft;
        int64_t rRel = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride +
                       (wOutputReal_ - 1) * tilingData_.wStride + tilingData_.wKernel - tilingData_.wInput -
                       tilingData_.padLeft;
        int64_t fRel = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padFront;
        int64_t bRel = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride +
                       (dOutputReal_ - 1) * tilingData_.dStride + tilingData_.dKernel - tilingData_.dInput -
                       tilingData_.padFront;
        leftOffsetToInputLeft_ = lRel >= 0 ? 0 : -lRel;
        rightOffsetToInputRight_ = rRel >= 0 ? rRel : 0;
        topOffsetToInputTop_ = tRel >= 0 ? 0 : -tRel;
        downOffsetToInputDown_ = dRel >= 0 ? dRel : 0;
        frontOffsetToInputFront_ = fRel >= 0 ? 0 : -fRel;
        backOffsetToInputBack_ = bRel >= 0 ? bRel : 0;
        dInputActualNoPad_ = dInputActualPad_ - frontOffsetToInputFront_ - backOffsetToInputBack_;
        hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
        dInputOffset_ = frontOffsetToInputFront_ == 0 ?
                            dInputOffset_ - tilingData_.padFront * tilingData_.hInput * tilingData_.wInput :
                            0;
        hInputOffset_ = topOffsetToInputTop_ == 0 ? hInputOffset_ - tilingData_.padTop * tilingData_.wInput : 0;
        wInputOffset_ = leftOffsetToInputLeft_ == 0 ? wInputOffset_ - tilingData_.padLeft : 0;
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ProcessEachLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::CopyIn()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    int64_t xGmOffset = highInputOffset_ + dInputOffset_ + hInputOffset_ + wInputOffset_;
    LoopModeParams loopModeParamsT1;
    if constexpr (IS_PAD == 1) {
        int64_t wAlignNoPad = CeilDivision(wInputActualNoPad_, blockSize_ / sizeof(T1)) * (blockSize_ / sizeof(T1));
        loopModeParamsT1.loop1Size = highAxisActual_;
        loopModeParamsT1.loop2Size = dInputActualNoPad_;
        loopModeParamsT1.loop1SrcStride = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * sizeof(T1);
        loopModeParamsT1.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * sizeof(T1);
        loopModeParamsT1.loop1DstStride = dInputActualNoPad_ * hInputActualNoPad_ * wAlignNoPad * sizeof(T1);
        loopModeParamsT1.loop2DstStride = hInputActualNoPad_ * wAlignNoPad * sizeof(T1);
    } else {
        loopModeParamsT1.loop1Size = highAxisActual_;
        loopModeParamsT1.loop2Size = dInputActualPad_;
        loopModeParamsT1.loop1SrcStride = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * sizeof(T1);
        loopModeParamsT1.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * sizeof(T1);
        loopModeParamsT1.loop1DstStride = dInputActualPad_ * hInputActualPad_ * wInputActualAlignedPad_ * sizeof(T1);
        loopModeParamsT1.loop2DstStride = hInputActualPad_ * wInputActualAlignedPad_ * sizeof(T1);
    }
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    DataCopyExtParams copyOutParamT1;
    if constexpr (IS_PAD == 1) {
        copyOutParamT1.blockCount = static_cast<uint16_t>(hInputActualNoPad_);
        copyOutParamT1.blockLen = static_cast<uint32_t>(wInputActualNoPad_ * sizeof(T1));
        copyOutParamT1.srcStride = static_cast<uint32_t>((tilingData_.wInput - wInputActualNoPad_) * sizeof(T1));
        copyOutParamT1.dstStride = 0;
        copyOutParamT1.rsv = 0;
    } else {
        copyOutParamT1.blockCount = static_cast<uint16_t>(hInputActualPad_);
        copyOutParamT1.blockLen = static_cast<uint32_t>(wInputActualPad_ * sizeof(T1));
        copyOutParamT1.srcStride = static_cast<uint32_t>((tilingData_.wInput - wInputActualPad_) * sizeof(T1));
        copyOutParamT1.dstStride = 0;
        copyOutParamT1.rsv = 0;
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], copyOutParamT1, paramsT1);
    inputQue_.EnQue(xLocal);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::DupBufferNegInf(
    __local_mem__ T1* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
{
    MicroAPI::RegTensor<T1> v0;
    SetNegInfReg<T1>(v0);
    MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loop; i++) {
        MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
    }
    preg = MicroAPI::UpdateMask<T1>(tail);
    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::CopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr, uint16_t batch, uint16_t deps, uint16_t rows,
    uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcDepStride,
    uint32_t srcRowStride, uint32_t dstBatchStride, uint32_t dstDepStride, uint32_t dstRowStride, uint32_t dstDepOffset,
    uint32_t dstRowOffset, uint32_t dstColOffset)
{
    MicroAPI::RegTensor<T1> v0;
    MicroAPI::UnalignReg u0;
    for (uint16_t i = 0; i < batch; i++) {
        for (uint16_t t = 0; t < deps; t++) {
            for (uint16_t j = 0; j < rows; j++) {
                __local_mem__ T1* curSrc = srcAddr + i * srcBatchStride + t * srcDepStride + j * srcRowStride;
                __local_mem__ T1* curDst = dstAddr + i * dstBatchStride + (t + dstDepOffset) * dstDepStride +
                                           (j + dstRowOffset) * dstRowStride + dstColOffset;
                for (uint16_t k = 0; k < loopCols; k++) {
                    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrc, repeatElm);
                    MicroAPI::DataCopyUnAlign(curDst, v0, u0, repeatElm);
                }
                MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrc, 0);
                MicroAPI::DataCopyUnAlign(curDst, v0, u0, tailCols);
                MicroAPI::DataCopyUnAlignPost(curDst, u0, 0);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::DupAndCopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr)
{
    uint16_t loopCols = wInputActualNoPad_ / vlT1_;
    uint16_t tailCols = wInputActualNoPad_ - loopCols * vlT1_;
    uint32_t wNoPadAlign = CeilDivision(wInputActualNoPad_, blockSize_ / sizeof(T1)) * blockSize_ / sizeof(T1);
    uint32_t totalInputPad = tilingData_.highAxisInner * dInputActualPad_ * hInputActualPad_ * wInputActualAlignedPad_;
    uint16_t loopDup = totalInputPad / vlT1_;
    uint32_t tailDup = totalInputPad - loopDup * vlT1_;
    uint32_t srcDepS = hInputActualNoPad_ * wNoPadAlign;
    uint32_t srcBatS = dInputActualNoPad_ * srcDepS;
    uint32_t dstDepS = hInputActualPad_ * wInputActualAlignedPad_;
    uint32_t dstBatS = dInputActualPad_ * dstDepS;
    __VEC_SCOPE__
    {
        DupBufferNegInf(dstAddr, vlT1_, loopDup, tailDup);
        CopyToCalcBuffer(
            dstAddr, srcAddr, highAxisActual_, dInputActualNoPad_, hInputActualNoPad_, loopCols, tailCols, vlT1_,
            srcBatS, srcDepS, wNoPadAlign, dstBatS, dstDepS, wInputActualAlignedPad_, frontOffsetToInputFront_,
            topOffsetToInputTop_, leftOffsetToInputLeft_);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::Compute()
{
    LocalTensor<T1> inputLocal = inputQue_.DeQue<T1>();
    __local_mem__ T1* inputQueAddr = (__local_mem__ T1*)inputLocal.GetPhyAddr();
    __local_mem__ T1* computeAddr = inputQueAddr;
    if constexpr (IS_PAD == 1) {
        LocalTensor<T1> caclBuffLocal = inputCalcBuff_.Get<T1>();
        __local_mem__ T1* inputBuffAddr = (__local_mem__ T1*)caclBuffLocal.GetPhyAddr();
        DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
        computeAddr = inputBuffAddr;
    }
    LocalTensor<T1> maxValueLocal = maxValueQue_.AllocTensor<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    __local_mem__ T1* maxValueAddr = (__local_mem__ T1*)maxValueLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    if (wOutputReal_ * RATIO > vlT1_) {
        SingleRowGatherNew(computeAddr, maxValueAddr, argmaxAddr);
    } else if (hOutputReal_ * wOutputReal_ * RATIO > vlT1_) {
        MultiRowGatherNew(computeAddr, maxValueAddr, argmaxAddr);
    } else if (dOutputReal_ * hOutputReal_ * wOutputReal_ * RATIO > vlT1_) {
        MultiDepGatherNew(computeAddr, maxValueAddr, argmaxAddr);
    } else {
        MultiNcGatherNew(computeAddr, maxValueAddr, argmaxAddr);
    }
    inputQue_.FreeTensor(inputLocal);
    maxValueQue_.EnQue(maxValueLocal);
    argmaxQue_.EnQue(argmaxLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ComputeBaseIndex(
    MicroAPI::RegTensor<UB_INDEXT>& srcReg, uint32_t wStrideOffset, uint32_t hInputActualPad, int32_t ncInputOffset,
    MicroAPI::RegTensor<UB_INDEXT>& t1Reg, MicroAPI::RegTensor<UB_INDEXT>& divResultReg,
    MicroAPI::RegTensor<UB_INDEXT>& wIndexRegUnpack)
{
    MicroAPI::RegTensor<UB_INDEXT> constReg, t3Reg, t2Reg;
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<UB_INDEXT, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<UB_INDEXT>(wStrideOffset));
    MicroAPI::Duplicate(t3Reg, static_cast<UB_INDEXT>(wStrideOffset * hInputActualPad));
    MicroAPI::Adds(srcReg, srcReg, -ncInputOffset, allMask);
    MicroAPI::Div(t1Reg, srcReg, t3Reg, allMask);
    MicroAPI::Muls(t2Reg, t1Reg, static_cast<UB_INDEXT>(-1 * wStrideOffset * hInputActualPad), allMask);
    MicroAPI::Add(t2Reg, srcReg, t2Reg, allMask);
    MicroAPI::Div(divResultReg, t2Reg, constReg, allMask);
    MicroAPI::Mul(t3Reg, divResultReg, constReg, allMask);
    MicroAPI::Sub(wIndexRegUnpack, t2Reg, t3Reg, allMask);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void
MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ConvertIndexWithoutPadAlignNew(
    MicroAPI::RegTensor<CAL_INDEXT>& t1Reg, MicroAPI::RegTensor<CAL_INDEXT>& divResultReg,
    MicroAPI::RegTensor<CAL_INDEXT>& wIndexRegUnpack, int32_t left, int32_t wInput, int32_t hIndexBase, int32_t hInput,
    int32_t dIndexBase, MicroAPI::RegTensor<CAL_INDEXT>& dstReg)
{
    MicroAPI::RegTensor<CAL_INDEXT> hIndexReg, dIndexReg, wIndexReg, divResultRegUnpack, dIndexRegUnpack, zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<CAL_INDEXT, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(zeroReg, static_cast<CAL_INDEXT>(0));
    MicroAPI::Adds(dIndexReg, t1Reg, dIndexBase, allMaskB32);
    MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMaskB32);
    MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMaskB32);
    if constexpr (IS_PAD == 1) {
        MicroAPI::Compare<CAL_INDEXT, CMPMODE::LT>(negInfMask, dIndexReg, zeroReg, allMaskB32);
        MicroAPI::Select(dIndexReg, zeroReg, dIndexReg, negInfMask);
        MicroAPI::Compare<CAL_INDEXT, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMaskB32);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<CAL_INDEXT, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMaskB32);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }
    MicroAPI::Muls(dIndexReg, dIndexReg, (wInput * hInput), allMaskB32);
    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMaskB32);
    MicroAPI::Add(dstReg, hIndexReg, dIndexReg, allMaskB32);
    MicroAPI::Add(dstReg, dstReg, wIndexReg, allMaskB32);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void
MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ConvertIndexWithoutPadAlignEasy(
    MicroAPI::RegTensor<UB_INDEXT>& srcReg, UB_INDEXT wStrideOffset, int32_t hInputActualPad, int32_t left,
    int32_t wInput, int32_t hIndexBase, int32_t hInput, int32_t dIndexBase, MicroAPI::RegTensor<UB_INDEXT>& dstReg,
    UB_INDEXT ncInputOffset)
{
    MicroAPI::RegTensor<UB_INDEXT> hIndexReg, dIndexReg, wIndexReg, constReg, t3Reg, divResultReg, t1Reg, t2Reg,
        wIndexRegUnpack, zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<UB_INDEXT, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<UB_INDEXT>(wStrideOffset));
    MicroAPI::Duplicate(t3Reg, static_cast<UB_INDEXT>(wStrideOffset * hInputActualPad));
    MicroAPI::Duplicate(zeroReg, static_cast<UB_INDEXT>(0));
    MicroAPI::Adds(srcReg, srcReg, -ncInputOffset, allMask);
    MicroAPI::Div(t1Reg, srcReg, t3Reg, allMask);
    MicroAPI::Muls(t2Reg, t1Reg, static_cast<UB_INDEXT>(-1 * wStrideOffset * hInputActualPad), allMask);
    MicroAPI::Add(t2Reg, srcReg, t2Reg, allMask);
    MicroAPI::Div(divResultReg, t2Reg, constReg, allMask);
    MicroAPI::Mul(t3Reg, divResultReg, constReg, allMask);
    MicroAPI::Sub(wIndexRegUnpack, t2Reg, t3Reg, allMask);
    MicroAPI::Adds(dIndexReg, t1Reg, dIndexBase, allMask);
    MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMask);
    MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMask);
    if constexpr (IS_PAD == 1) {
        MicroAPI::Compare<UB_INDEXT, CMPMODE::LT>(negInfMask, dIndexReg, zeroReg, allMask);
        MicroAPI::Select(dIndexReg, zeroReg, dIndexReg, negInfMask);
        MicroAPI::Compare<UB_INDEXT, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMask);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<UB_INDEXT, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMask);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }
    MicroAPI::Muls(dIndexReg, dIndexReg, (wInput * hInput), allMask);
    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMask);
    MicroAPI::Add(dstReg, hIndexReg, dIndexReg, allMask);
    MicroAPI::Add(dstReg, dstReg, wIndexReg, allMask);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void
MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ConvertIndexWithoutPadAlignNc(
    MicroAPI::RegTensor<UB_INDEXT>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, int32_t left,
    int32_t wInput, int32_t hIndexBase, int32_t hInput, int32_t dIndexBase, MicroAPI::RegTensor<UB_INDEXT>& dstReg,
    int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize)
{
    MicroAPI::RegTensor<UB_INDEXT> ncIndexReg, divResultReg, constReg;
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<UB_INDEXT, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Arange(ncIndexReg, static_cast<UB_INDEXT>(0));
    MicroAPI::Duplicate(constReg, static_cast<UB_INDEXT>(ncOutputCount));
    MicroAPI::Div(divResultReg, ncIndexReg, constReg, allMask);
    MicroAPI::Muls(divResultReg, divResultReg, inputNcSize, allMask);
    MicroAPI::Sub(srcReg, srcReg, divResultReg, allMask);
    ConvertIndexWithoutPadAlignEasy(
        srcReg, wStrideOffset, hInputActualPad, left, wInput, hIndexBase, hInput, dIndexBase, dstReg, ncInputOffset);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ProcessW(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, UB_INDEXT hOffset, uint16_t wStrideOffset,
    uint16_t hInputActualPad, MicroAPI::RegTensor<UB_INDEXT>& indexReg, uint16_t dKernel, uint16_t hKernel,
    uint16_t wKernel, uint16_t repeatElem, UB_INDEXT outputOffset, MicroAPI::RegTensor<UB_INDEXT>& maxIndexReg,
    uint16_t dDilation, uint16_t hDilation, uint16_t wDilation)
{
    MicroAPI::RegTensor<UB_INDEXT> indexWithOffset;
    MicroAPI::RegTensor<T1> calcReg;
    uint32_t maskCount = repeatElem;
    MicroAPI::MaskReg allMaskU16 = MicroAPI::CreateMask<UB_INDEXT, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<T1>(maskCount);
    MicroAPI::RegTensor<T1> maxReg;
    MicroAPI::MaskReg neMask, gtMask;
    MicroAPI::UnalignReg u0;
    __local_mem__ T1* maxValueAddrLocal = maxValueAddr + outputOffset;
    SetNegInfReg<T1>(maxReg);
    MicroAPI::Adds(maxIndexReg, indexReg, hOffset, allMaskU16);
    for (uint16_t d = 0; d < dKernel; d++) {
        for (uint16_t i = 0; i < hKernel; i++) {
            for (uint16_t j = 0; j < wKernel; j++) {
                UB_INDEXT relIndex =
                    d * hInputActualPad * wStrideOffset * dDilation + i * wStrideOffset * hDilation + j * wDilation;
                UB_INDEXT offset = static_cast<UB_INDEXT>(hOffset + relIndex);
                MicroAPI::Adds(indexWithOffset, indexReg, offset, allMaskU16);
                if constexpr (std::is_same<T1, bfloat16_t>::value || std::is_same<T1, float16_t>::value) {
                    MicroAPI::DataCopyGather(
                        calcReg, computeAddr, (MicroAPI::RegTensor<uint16_t>&)indexWithOffset, gatherMask);
                } else {
                    MicroAPI::DataCopyGather(
                        calcReg, computeAddr, (MicroAPI::RegTensor<uint32_t>&)indexWithOffset, gatherMask);
                }
                MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, calcReg, maxReg, gatherMask);
                MicroAPI::Compare<T1, CMPMODE::NE>(neMask, calcReg, calcReg, gatherMask);
                MicroAPI::MaskOr(gtMask, gtMask, neMask, gatherMask);
                MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
                MicroAPI::Max(maxReg, maxReg, calcReg, gatherMask);
            }
        }
    }
    MicroAPI::DataCopyUnAlign(maxValueAddrLocal, maxReg, u0, repeatElem);
    MicroAPI::DataCopyUnAlignPost(maxValueAddrLocal, u0, 0);
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ComputeV2Parts(
    uint16_t totalElem, uint16_t v2Part[4])
{
    v2Part[0] = v2Part[1] = v2Part[2] = v2Part[3] = 0;
    uint16_t remaining = totalElem;
    for (uint16_t i = 0; i < 4 && remaining > 0; i++) {
        v2Part[i] = remaining > vlT2_ ? vlT2_ : remaining;
        remaining -= v2Part[i];
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::WriteCalToT2(
    MicroAPI::RegTensor<CAL_INDEXT>& reg, __local_mem__ T2*& addr, const uint16_t v2Part[4], uint16_t cnt,
    MicroAPI::UnalignReg& u1)
{
    MicroAPI::RegTensor<int32_t> regTep;
    MicroAPI::RegTensor<T2> regT2;
    if constexpr (sizeof(CAL_INDEXT) == sizeof(T2)) {
        MicroAPI::DataCopyUnAlign(addr, reg, u1, cnt);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    } else if constexpr (sizeof(CAL_INDEXT) * 2 == sizeof(T2)) {
        AscendC::MicroAPI::UnPack<T2, CAL_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, reg);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[0]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, CAL_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, reg);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[1]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    } else {
        AscendC::MicroAPI::UnPack<int32_t, CAL_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(regTep, reg);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[0]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[1]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<int32_t, CAL_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(regTep, reg);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[2]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[3]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::WriteUbToT2(
    MicroAPI::RegTensor<UB_INDEXT>& reg, __local_mem__ T2*& addr, const uint16_t v2Part[4], uint16_t cnt,
    MicroAPI::UnalignReg& u1)
{
    MicroAPI::RegTensor<int32_t> regTep;
    MicroAPI::RegTensor<T2> regT2;
    if constexpr (sizeof(UB_INDEXT) == sizeof(T2)) {
        MicroAPI::DataCopyUnAlign(addr, reg, u1, cnt);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    } else if constexpr (sizeof(UB_INDEXT) * 2 == sizeof(T2)) {
        AscendC::MicroAPI::UnPack<T2, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, reg);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[0]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, reg);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[1]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    } else {
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(regTep, reg);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[0]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[1]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(regTep, reg);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[2]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
        AscendC::MicroAPI::UnPack<T2, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(regT2, regTep);
        MicroAPI::DataCopyUnAlign(addr, regT2, u1, v2Part[3]);
        MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::ConvertAndWriteArgmax(
    MicroAPI::RegTensor<UB_INDEXT>& t1Reg, MicroAPI::RegTensor<UB_INDEXT>& divResultReg,
    MicroAPI::RegTensor<UB_INDEXT>& wIndexRegUnpack, int32_t left, int32_t wInput, int32_t hIndexBase, int32_t hInput,
    int32_t dIndexBase, __local_mem__ T2*& argmaxAddrLocal, const uint16_t v2Part[4], uint16_t cnt,
    MicroAPI::UnalignReg& u1)
{
    MicroAPI::RegTensor<CAL_INDEXT> maxIndexConvertReg;
    MicroAPI::RegTensor<CAL_INDEXT> t1RegCal, divResultRegCal, wIndexRegUnpackCal;
    if constexpr (sizeof(UB_INDEXT) == sizeof(CAL_INDEXT)) {
        ConvertIndexWithoutPadAlignNew(
            t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase, maxIndexConvertReg);
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, v2Part, cnt, u1);
    } else if constexpr (sizeof(UB_INDEXT) * 2 == sizeof(CAL_INDEXT)) {
        // LOWEST half
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(t1RegCal, t1Reg);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(
            divResultRegCal, divResultReg);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(
            wIndexRegUnpackCal, wIndexRegUnpack);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t lowPart[4] = {v2Part[0], v2Part[1], 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, lowPart, v2Part[0], u1);
        // HIGHEST half
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(t1RegCal, t1Reg);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            divResultRegCal, divResultReg);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            wIndexRegUnpackCal, wIndexRegUnpack);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t highPart[4] = {v2Part[2], v2Part[3], 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, highPart, v2Part[2], u1);
    } else {
        MicroAPI::RegTensor<int32_t> t1RegTep, divResultRegTep, wIndexRegUnpackTep;
        // Quarter 0-1
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(t1RegTep, t1Reg);
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(
            divResultRegTep, divResultReg);
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::LOWEST>(
            wIndexRegUnpackTep, wIndexRegUnpack);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(t1RegCal, t1RegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
            divResultRegCal, divResultRegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
            wIndexRegUnpackCal, wIndexRegUnpackTep);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t q0Part[4] = {v2Part[0], 0, 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, q0Part, v2Part[0], u1);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(t1RegCal, t1RegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            divResultRegCal, divResultRegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            wIndexRegUnpackCal, wIndexRegUnpackTep);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t q1Part[4] = {v2Part[1], 0, 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, q1Part, v2Part[1], u1);
        // Quarter 2-3
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(t1RegTep, t1Reg);
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            divResultRegTep, divResultReg);
        AscendC::MicroAPI::UnPack<int32_t, UB_INDEXT, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            wIndexRegUnpackTep, wIndexRegUnpack);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(t1RegCal, t1RegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
            divResultRegCal, divResultRegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
            wIndexRegUnpackCal, wIndexRegUnpackTep);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t q2Part[4] = {v2Part[2], 0, 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, q2Part, v2Part[2], u1);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(t1RegCal, t1RegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            divResultRegCal, divResultRegTep);
        AscendC::MicroAPI::UnPack<CAL_INDEXT, int32_t, AscendC::MicroAPI::HighLowPart::HIGHEST>(
            wIndexRegUnpackCal, wIndexRegUnpackTep);
        ConvertIndexWithoutPadAlignNew(
            t1RegCal, divResultRegCal, wIndexRegUnpackCal, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg);
        uint16_t q3Part[4] = {v2Part[3], 0, 0, 0};
        WriteCalToT2(maxIndexConvertReg, argmaxAddrLocal, q3Part, v2Part[3], u1);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::SingleRowGatherNew(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t loopW = wOutputReal_ / vlT1_;
    uint16_t repeatsElem = vlT1_;
    uint16_t tailRepeatsElem = wOutputReal_ - loopW * vlT1_;
    uint16_t dKernel = tilingData_.dKernel, hKernel = tilingData_.hKernel, wKernel = tilingData_.wKernel;
    if (tailRepeatsElem == 0) {
        loopW--;
        tailRepeatsElem = repeatsElem;
    }
    uint16_t v2Part[4], v2PartTail[4];
    ComputeV2Parts(repeatsElem, v2Part);
    ComputeV2Parts(tailRepeatsElem, v2PartTail);
    uint16_t wStride = tilingData_.wStride, hStride = tilingData_.hStride, dStride = tilingData_.dStride;
    int32_t left = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft;
    int32_t hIndexBase = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padTop;
    int32_t dIndexBase = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padFront;
    int32_t hInput = tilingData_.hInput, wInput = tilingData_.wInput;
    uint16_t highAxisActual = highAxisActual_, dInputActualPad = dInputActualPad_, hInputActualPad = hInputActualPad_;
    uint16_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint16_t dOutputActual = dOutputReal_, hOutputActual = hOutputReal_, wOutputActual = wOutputReal_;
    uint16_t dDilation = tilingData_.dDilation, hDilation = tilingData_.hDilation, wDilation = tilingData_.wDilation;

    for (uint16_t nc = 0; nc < highAxisActual; nc++) {
        for (uint16_t dLoop = 0; dLoop < dOutputActual; dLoop++) {
            for (uint16_t hLoop = 0; hLoop < hOutputActual; hLoop++) {
                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<UB_INDEXT> indexReg, maxIndexReg;
                    MicroAPI::RegTensor<UB_INDEXT> t1Reg, divResultReg, wIndexRegUnpack;
                    MicroAPI::UnalignReg u1;
                    MicroAPI::Arange(indexReg, static_cast<UB_INDEXT>(0));
                    MicroAPI::MaskReg preg = MicroAPI::CreateMask<UB_INDEXT, MicroAPI::MaskPattern::ALL>();
                    MicroAPI::Muls(indexReg, indexReg, static_cast<UB_INDEXT>(wStride), preg);
                    UB_INDEXT ncInputOffset = nc * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
                    UB_INDEXT ncOutOffset = nc * dOutputActual * hOutputActual * wOutputActual;
                    __local_mem__ T2* argmaxAddrLocal =
                        argmaxAddr + ncOutOffset + dLoop * hOutputActual * wOutputActual + hLoop * wOutputActual;

                    for (uint16_t wLoop = 0; wLoop < loopW; wLoop++) {
                        UB_INDEXT wOffset = ncInputOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad +
                                            hLoop * wInputActualAlignedPad * hStride + wLoop * repeatsElem * wStride;
                        UB_INDEXT wOutOffset = ncOutOffset + dLoop * hOutputActual * wOutputActual +
                                               hLoop * wOutputActual + wLoop * repeatsElem;
                        ProcessW(
                            computeAddr, maxValueAddr, wOffset, wInputActualAlignedPad, hInputActualPad, indexReg,
                            dKernel, hKernel, wKernel, repeatsElem, wOutOffset, maxIndexReg, dDilation, hDilation,
                            wDilation);
                        ComputeBaseIndex(
                            maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                            wIndexRegUnpack);
                        ConvertAndWriteArgmax(
                            t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase,
                            argmaxAddrLocal, v2Part, repeatsElem, u1);
                    }
                    UB_INDEXT wOffsetTail = ncInputOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad +
                                            hLoop * wInputActualAlignedPad * hStride + loopW * repeatsElem * wStride;
                    UB_INDEXT wOutOffsetTail = ncOutOffset + dLoop * hOutputActual * wOutputActual +
                                               hLoop * wOutputActual + loopW * repeatsElem;
                    ProcessW(
                        computeAddr, maxValueAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg,
                        dKernel, hKernel, wKernel, tailRepeatsElem, wOutOffsetTail, maxIndexReg, dDilation, hDilation,
                        wDilation);
                    ComputeBaseIndex(
                        maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                        wIndexRegUnpack);
                    ConvertAndWriteArgmax(
                        t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase,
                        argmaxAddrLocal, v2PartTail, tailRepeatsElem, u1);
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::MultiRowGatherNew(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t dKernel = tilingData_.dKernel, wKernel = tilingData_.wKernel, hKernel = tilingData_.hKernel;
    uint16_t wStride = tilingData_.wStride, hStride = tilingData_.hStride, dStride = tilingData_.dStride;
    uint16_t wOutputActual = wOutputReal_;
    uint16_t hBatchCount = vlT1_ / wOutputReal_;
    uint16_t rate2D = wInputActualAlignedPad_ * hStride;
    uint16_t hLoopTimes = hOutputReal_ / hBatchCount;
    uint16_t hTail = hOutputReal_ - hLoopTimes * hBatchCount;
    if (hTail == 0) {
        hLoopTimes--;
        hTail = hBatchCount;
    }
    uint16_t repeatsElem = hBatchCount * wOutputReal_;
    uint16_t tailRepeatsElem = hTail * wOutputReal_;
    uint16_t v2Part[4], v2PartTail[4];
    ComputeV2Parts(repeatsElem, v2Part);
    ComputeV2Parts(tailRepeatsElem, v2PartTail);
    int32_t left = wAxisIndex_ * tilingData_.wOutputInner * wStride - tilingData_.padLeft;
    int32_t hIndexBase = hAxisIndex_ * tilingData_.hOutputInner * hStride - tilingData_.padTop;
    int32_t dIndexBase = dAxisIndex_ * tilingData_.dOutputInner * dStride - tilingData_.padFront;
    int32_t hInput = tilingData_.hInput, wInput = tilingData_.wInput;
    uint16_t highAxisActual = highAxisActual_, dInputActualPad = dInputActualPad_, hInputActualPad = hInputActualPad_;
    uint16_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint16_t dOutputActual = dOutputReal_, hOutputActual = hOutputReal_;
    uint16_t dDilation = tilingData_.dDilation, hDilation = tilingData_.hDilation, wDilation = tilingData_.wDilation;

    for (uint16_t nc = 0; nc < highAxisActual; nc++) {
        for (uint16_t dLoop = 0; dLoop < dOutputActual; dLoop++) {
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<UB_INDEXT> indexReg, maxIndexReg;
                MicroAPI::RegTensor<UB_INDEXT> t1Reg, divResultReg, wIndexRegUnpack;
                MicroAPI::UnalignReg u1;
                UB_INDEXT ncInputOffset = nc * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
                __local_mem__ T2* argmaxAddrLocal = argmaxAddr + nc * dOutputActual * hOutputActual * wOutputActual +
                                                    dLoop * hOutputActual * wOutputActual;
                CalGatterIndex2D<UB_INDEXT>(indexReg, rate2D, wOutputActual, wStride);
                for (uint16_t hLoop = 0; hLoop < hLoopTimes; hLoop++) {
                    UB_INDEXT wOffset = ncInputOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad +
                                        hLoop * hBatchCount * hStride * wInputActualAlignedPad;
                    UB_INDEXT wOutOffset = nc * dOutputActual * hOutputActual * wOutputActual +
                                           dLoop * hOutputActual * wOutputActual + hLoop * hBatchCount * wOutputActual;
                    ProcessW(
                        computeAddr, maxValueAddr, wOffset, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel,
                        hKernel, wKernel, repeatsElem, wOutOffset, maxIndexReg, dDilation, hDilation, wDilation);
                    ComputeBaseIndex(
                        maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                        wIndexRegUnpack);
                    ConvertAndWriteArgmax(
                        t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase,
                        argmaxAddrLocal, v2Part, repeatsElem, u1);
                }
                UB_INDEXT wOffsetTail = ncInputOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad +
                                        hLoopTimes * hBatchCount * hStride * wInputActualAlignedPad;
                UB_INDEXT wOutOffsetTail = nc * dOutputActual * hOutputActual * wOutputActual +
                                           dLoop * hOutputActual * wOutputActual +
                                           hLoopTimes * hBatchCount * wOutputActual;
                ProcessW(
                    computeAddr, maxValueAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel,
                    hKernel, wKernel, tailRepeatsElem, wOutOffsetTail, maxIndexReg, dDilation, hDilation, wDilation);
                ComputeBaseIndex(
                    maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                    wIndexRegUnpack);
                ConvertAndWriteArgmax(
                    t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase, argmaxAddrLocal,
                    v2PartTail, tailRepeatsElem, u1);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::MultiDepGatherNew(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t dKernel = tilingData_.dKernel, wKernel = tilingData_.wKernel, hKernel = tilingData_.hKernel;
    uint16_t wStride = tilingData_.wStride, hStride = tilingData_.hStride, dStride = tilingData_.dStride;
    uint16_t wOutputActual = wOutputReal_, hOutputActual = hOutputReal_, dOutputActual = dOutputReal_;
    uint16_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t dBatchCount = vlT1_ / hwOutputActual;
    uint16_t dLoopTimes = dOutputActual / dBatchCount;
    uint16_t dTail = dOutputActual - dLoopTimes * dBatchCount;
    if (dTail == 0) {
        dLoopTimes--;
        dTail = dBatchCount;
    }
    uint16_t repeatsElem = dBatchCount * hwOutputActual;
    uint16_t tailRepeatsElem = dTail * hwOutputActual;
    uint16_t v2Part[4], v2PartTail[4];
    ComputeV2Parts(repeatsElem, v2Part);
    ComputeV2Parts(tailRepeatsElem, v2PartTail);
    int32_t left = wAxisIndex_ * tilingData_.wOutputInner * wStride - tilingData_.padLeft;
    int32_t hIndexBase = hAxisIndex_ * tilingData_.hOutputInner * hStride - tilingData_.padTop;
    int32_t dIndexBase = dAxisIndex_ * tilingData_.dOutputInner * dStride - tilingData_.padFront;
    int32_t hInput = tilingData_.hInput, wInput = tilingData_.wInput;
    uint16_t highAxisActual = highAxisActual_, dInputActualPad = dInputActualPad_, hInputActualPad = hInputActualPad_;
    uint16_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint16_t rate2D = wInputActualAlignedPad * hStride;
    uint16_t rate3D = wInputActualAlignedPad * hInputActualPad * dStride;
    uint16_t dDilation = tilingData_.dDilation, hDilation = tilingData_.hDilation, wDilation = tilingData_.wDilation;

    for (uint16_t nc = 0; nc < highAxisActual; nc++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<UB_INDEXT> indexReg, maxIndexReg;
            MicroAPI::RegTensor<UB_INDEXT> t1Reg, divResultReg, wIndexRegUnpack;
            MicroAPI::UnalignReg u1;
            UB_INDEXT ncInputOffset = nc * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
            __local_mem__ T2* argmaxAddrLocal = argmaxAddr + nc * dOutputActual * hwOutputActual;
            CalGatterIndex3D<UB_INDEXT>(indexReg, rate3D, rate2D, hOutputActual, wOutputActual, wStride);
            for (uint16_t dLoop = 0; dLoop < dLoopTimes; dLoop++) {
                UB_INDEXT wOffset =
                    ncInputOffset + dLoop * dBatchCount * dStride * hInputActualPad * wInputActualAlignedPad;
                UB_INDEXT wOutOffset = nc * dOutputActual * hwOutputActual + dLoop * dBatchCount * hwOutputActual;
                ProcessW(
                    computeAddr, maxValueAddr, wOffset, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel,
                    hKernel, wKernel, repeatsElem, wOutOffset, maxIndexReg, dDilation, hDilation, wDilation);
                ComputeBaseIndex(
                    maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                    wIndexRegUnpack);
                ConvertAndWriteArgmax(
                    t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase, argmaxAddrLocal,
                    v2Part, repeatsElem, u1);
            }
            UB_INDEXT wOffsetTail =
                ncInputOffset + dLoopTimes * dBatchCount * dStride * hInputActualPad * wInputActualAlignedPad;
            UB_INDEXT wOutOffsetTail = nc * dOutputActual * hwOutputActual + dLoopTimes * dBatchCount * hwOutputActual;
            ProcessW(
                computeAddr, maxValueAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel,
                hKernel, wKernel, tailRepeatsElem, wOutOffsetTail, maxIndexReg, dDilation, hDilation, wDilation);
            ComputeBaseIndex(
                maxIndexReg, wInputActualAlignedPad, hInputActualPad, ncInputOffset, t1Reg, divResultReg,
                wIndexRegUnpack);
            ConvertAndWriteArgmax(
                t1Reg, divResultReg, wIndexRegUnpack, left, wInput, hIndexBase, hInput, dIndexBase, argmaxAddrLocal,
                v2PartTail, tailRepeatsElem, u1);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::MultiNcGatherNew(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t dKernel = tilingData_.dKernel, wKernel = tilingData_.wKernel, hKernel = tilingData_.hKernel;
    uint16_t wStride = tilingData_.wStride, hStride = tilingData_.hStride, dStride = tilingData_.dStride;
    uint16_t wOutputActual = wOutputReal_, hOutputActual = hOutputReal_, dOutputActual = dOutputReal_;
    uint16_t dhwOutputActual = dOutputActual * hOutputActual * wOutputActual;
    uint16_t ncBatchCount = vlT1_ / dhwOutputActual;
    uint16_t ncLoopTimes = highAxisActual_ / ncBatchCount;
    uint16_t ncTail = highAxisActual_ - ncLoopTimes * ncBatchCount;
    if (ncTail == 0) {
        ncLoopTimes--;
        ncTail = ncBatchCount;
    }
    uint16_t repeatsElem = ncBatchCount * dhwOutputActual;
    uint16_t tailRepeatsElem = ncTail * dhwOutputActual;
    uint16_t v2Part[4], v2PartTail[4];
    ComputeV2Parts(repeatsElem, v2Part);
    ComputeV2Parts(tailRepeatsElem, v2PartTail);
    int32_t left = wAxisIndex_ * tilingData_.wOutputInner * wStride - tilingData_.padLeft;
    int32_t hIndexBase = hAxisIndex_ * tilingData_.hOutputInner * hStride - tilingData_.padTop;
    int32_t dIndexBase = dAxisIndex_ * tilingData_.dOutputInner * dStride - tilingData_.padFront;
    int32_t hInput = tilingData_.hInput, wInput = tilingData_.wInput;
    uint16_t dInputActualPad = dInputActualPad_, hInputActualPad = hInputActualPad_;
    uint16_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint16_t rate2D = wInputActualAlignedPad * hStride;
    uint16_t rate3D = wInputActualAlignedPad * hInputActualPad * dStride;
    uint16_t rate4D = wInputActualAlignedPad * hInputActualPad * dInputActualPad;
    uint16_t dDilation = tilingData_.dDilation, hDilation = tilingData_.hDilation, wDilation = tilingData_.wDilation;
    int32_t ncInputOffset = 0;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<UB_INDEXT> indexReg, maxIndexReg;
        MicroAPI::RegTensor<UB_INDEXT> maxIndexConvertReg;
        MicroAPI::UnalignReg u1;
        __local_mem__ T2* argmaxAddrLocal = argmaxAddr;
        CalGatterIndex4D<UB_INDEXT>(
            indexReg, rate4D, rate3D, rate2D, dOutputActual, hOutputActual, wOutputActual, wStride);
        for (uint16_t ncLoop = 0; ncLoop < ncLoopTimes; ncLoop++) {
            UB_INDEXT wOffset = ncLoop * ncBatchCount * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
            UB_INDEXT wOutOffset = ncLoop * ncBatchCount * dhwOutputActual;
            ProcessW(
                computeAddr, maxValueAddr, wOffset, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel, hKernel,
                wKernel, repeatsElem, wOutOffset, maxIndexReg, dDilation, hDilation, wDilation);
            ConvertIndexWithoutPadAlignNc(
                maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput, dIndexBase,
                maxIndexConvertReg, ncInputOffset, dhwOutputActual,
                dInputActualPad * hInputActualPad * wInputActualAlignedPad);
            WriteUbToT2(maxIndexConvertReg, argmaxAddrLocal, v2Part, repeatsElem, u1);
        }
        UB_INDEXT wOffsetTail = ncLoopTimes * ncBatchCount * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
        UB_INDEXT wOutOffsetTail = ncLoopTimes * ncBatchCount * dhwOutputActual;
        ProcessW(
            computeAddr, maxValueAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel, hKernel,
            wKernel, tailRepeatsElem, wOutOffsetTail, maxIndexReg, dDilation, hDilation, wDilation);
        ConvertIndexWithoutPadAlignNc(
            maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput, dIndexBase,
            maxIndexConvertReg, ncInputOffset, dhwOutputActual,
            dInputActualPad * hInputActualPad * wInputActualAlignedPad);
        WriteUbToT2(maxIndexConvertReg, argmaxAddrLocal, v2PartTail, tailRepeatsElem, u1);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, typename UB_INDEXT, typename CAL_INDEXT>
__aicore__ inline void MaxPool3DWithArgmaxV2GatherKernel<T1, T2, IS_PAD, UB_INDEXT, CAL_INDEXT>::CopyOut()
{
    LocalTensor<T1> maxValueLocal = maxValueQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();
    int64_t outputPlaneSize = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t yGmOffset = highAxisIndex_ * tilingData_.highAxisInner * outputPlaneSize +
                        dAxisIndex_ * tilingData_.dOutputInner * tilingData_.hOutput * tilingData_.wOutput +
                        hAxisIndex_ * tilingData_.hOutputInner * tilingData_.wOutput +
                        wAxisIndex_ * tilingData_.wOutputInner;
    int64_t argmaxGmOffset = yGmOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop2Size = dOutputReal_;
    loopModeParamsT1.loop1SrcStride = dOutputReal_ * hOutputReal_ * wOutputActualAligned_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = hOutputReal_ * wOutputActualAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput * sizeof(T1);
    loopModeParamsT1.loop2DstStride = tilingData_.hOutput * tilingData_.wOutput * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1;
    copyOutParamT1.blockCount = static_cast<uint16_t>(hOutputReal_);
    copyOutParamT1.blockLen = static_cast<uint32_t>(wOutputReal_ * sizeof(T1));
    copyOutParamT1.srcStride = static_cast<uint32_t>((wOutputActualAligned_ - wOutputReal_) * sizeof(T1));
    copyOutParamT1.dstStride = static_cast<uint32_t>((tilingData_.wOutput - wOutputReal_) * sizeof(T1));
    copyOutParamT1.rsv = 0;
    DataCopyPad(yGm_[yGmOffset], maxValueLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    LoopModeParams loopModeParamsT2;
    loopModeParamsT2.loop1Size = highAxisActual_;
    loopModeParamsT2.loop2Size = dOutputReal_;
    loopModeParamsT2.loop1SrcStride = dOutputReal_ * hOutputReal_ * wOutputActualAligned_ * sizeof(T2);
    loopModeParamsT2.loop2SrcStride = hOutputReal_ * wOutputActualAligned_ * sizeof(T2);
    loopModeParamsT2.loop1DstStride = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput * sizeof(T2);
    loopModeParamsT2.loop2DstStride = tilingData_.hOutput * tilingData_.wOutput * sizeof(T2);
    SetLoopModePara(loopModeParamsT2, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT2;
    copyOutParamT2.blockCount = static_cast<uint16_t>(hOutputReal_);
    copyOutParamT2.blockLen = static_cast<uint32_t>(wOutputReal_ * sizeof(T2));
    copyOutParamT2.srcStride = static_cast<uint32_t>((wOutputActualAligned_ - wOutputReal_) * sizeof(T2));
    copyOutParamT2.dstStride = static_cast<uint32_t>((tilingData_.wOutput - wOutputReal_) * sizeof(T2));
    copyOutParamT2.rsv = 0;
    DataCopyPad(argmaxGm_[argmaxGmOffset], argmaxLocal, copyOutParamT2);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    maxValueQue_.FreeTensor(maxValueLocal);
    argmaxQue_.FreeTensor(argmaxLocal);
}

} // namespace MaxPool3DWithArgmaxV2GatherNameSpace
#endif