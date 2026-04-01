// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef MAX_POOL_GRAD_SMALL_KERNEL_H
// #define MAX_POOL_GRAD_SMALL_KERNEL_H

// #include "kernel_operator.h"
// #include "kernel_tiling/kernel_tiling.h"
// #include "../inc/platform.h"
// #include "max_pool_grad_struct.h"
// #include "max_pool_grad_backward_base.h"
// #include "../../../max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_base.h"

// namespace MaxPoolGradNCHWSmallKernelNameSpace {
// using namespace AscendC;
// using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
// using MaxPoolGradNCHWNameSpace::GenInitial1DIndices;
// using MaxPoolGradNCHWNameSpace::GenInitial2DIndices;
// using MaxPoolGradNCHWNameSpace::GenInitial3DIndices;

// constexpr uint32_t BUFFER_NUM = 2;
// constexpr int64_t RATIO = 2;

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// class PoolGradNCHWSmallKernel
//     : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE> {
//     using Base =
//         MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>;

// public:
//     __aicore__ inline PoolGradNCHWSmallKernel(TPipe& pipeIn, const MaxPoolGradNCHWTilingCommonData& tilingData)
//         : pipe_(pipeIn), tilingData_(tilingData)
//     {}

//     __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
//     __aicore__ inline void Compute();
//     __aicore__ inline void Process();
//     __aicore__ inline void ForwardScalarCompute();
//     __aicore__ inline void ConvertIndexWithoutPadAlign(
//         MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, TYPE_ARGMAX left, TYPE_ARGMAX wInput,
//         TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg, int32_t ncInputOffset);
//     __aicore__ inline void ProcessW(
//         __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
//         MicroAPI::RegTensor<int32_t>& indexReg, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
//         MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation, uint32_t wDilation);
//     __aicore__ inline void ConvertIndexWithoutPadAlignNc(
//         MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, TYPE_ARGMAX left,
//         TYPE_ARGMAX wInput, TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg,
//         int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize);
//     __aicore__ inline void MultiNcGather(__local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
//     __aicore__ inline void MultiRowGather(
//         __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
//     __aicore__ inline void SingleRowGather(
//         __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
//     __aicore__ inline void DupBufferNegInf(
//         __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail);
//     __aicore__ inline void CopyToCalcBuffer(
//         __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
//         uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride,
//         uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset);
//     __aicore__ inline void DupAndCopyToCalcBuffer(
//         __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr);
//     __aicore__ inline void CopyIn();

//     TPipe& pipe_;
//     const MaxPoolGradNCHWTilingCommonData& tilingData_;
//     TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
//     TBuf<TPosition::VECCALC> inputCalcBuff_;
//     TBuf<TPosition::VECCALC> argmaxBuff_;

//     GlobalTensor<TYPE_ARGMAX> argmaxGm_;
//     GlobalTensor<TYPE_ORIG_X> xGm_;

//     int64_t hInputActualPad_ = 0;
//     int64_t wInputActualPad_ = 0;
//     int64_t wInputActualAlignedPad_ = 0;
//     int64_t leftOffsetToInputLeft_ = 0;
//     int64_t rightOffsetToInputRight_ = 0;
//     int64_t topOffsetToInputTop_ = 0;
//     int64_t downOffsetToInputDown_ = 0;
//     int64_t highInputOffset_ = 0;
//     int64_t forwardhInputOffset_ = 0;
//     int64_t forwardwInputOffset_ = 0;
//     int64_t hInputActualNoPad_ = 0;
//     int64_t wInputActualNoPad_ = 0;
//     int64_t wOutputActualAligned_ = 0;
//     int64_t forwardHighAxisIndex_ = 0;
//     int64_t forwardhighAxisActual_ = 0;
//     int64_t forwardHAxisIndex_ = 0;
//     int64_t hOutputReal_ = 0;
//     int64_t forwardWAxisIndex_ = 0;
//     int64_t wOutputReal_ = 0;
//     bool IS_PAD = false;

//     constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
//     constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
//     constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
//         BLOCK_SIZE / sizeof(TYPE_ORIG_X) >= BLOCK_SIZE / sizeof(TYPE_ARGMAX) ? BLOCK_SIZE / sizeof(TYPE_ORIG_X) :
//                                                                                BLOCK_SIZE / sizeof(TYPE_ARGMAX);
//     constexpr static uint16_t vlT1_ = platform::GetVRegSize() / sizeof(TYPE_ORIG_X);
// };

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Init(
//     GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
// {
//     Base::ParseTilingData(tilingData_);
//     Base::blockIdx_ = GetBlockIdx();
//     if (Base::blockIdx_ >= Base::usedCoreNum_) {
//         return;
//     }
//     Base::curCoreProcessNum_ =
//         (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ : Base::normalCoreProcessNum_;
//     xGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)orig_x);
//     Base::gradGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)grads);
//     Base::yGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)y);

//     IS_PAD = tilingData_.padH != 0 || tilingData_.padW != 0;
//     pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
//     if (IS_PAD) {
//         pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
//     }
//     pipe_.InitBuffer(argmaxBuff_, Base::argmaxBufferSize_);
//     pipe_.InitBuffer(Base::outputQue_, BUFFER_NUM, Base::outputBufferSize_);
//     pipe_.InitBuffer(Base::gradQue_, BUFFER_NUM, Base::gradBufferSize_);
//     pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Compute()
// {
//     LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.DeQue<TYPE_ORIG_X>();
//     LocalTensor<TYPE_ORIG_X> caclBuffLocal;
//     __local_mem__ TYPE_ORIG_X* inputBuffAddr;
//     __local_mem__ TYPE_ORIG_X* inputQueAddr = (__local_mem__ TYPE_ORIG_X*)inputLocal.GetPhyAddr();
//     __local_mem__ TYPE_ORIG_X* computeAddr = inputQueAddr;
//     if (IS_PAD) {
//         caclBuffLocal = inputCalcBuff_.Get<TYPE_ORIG_X>();
//         inputBuffAddr = (__local_mem__ TYPE_ORIG_X*)caclBuffLocal.GetPhyAddr();
//         DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
//         computeAddr = inputBuffAddr;
//     }
//     uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
//     LocalTensor<computeType> yLocal = Base::outputQue_.AllocTensor<computeType>();
//     Duplicate(yLocal, computeType(0), calCount);
//     LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.DeQue<TYPE_ORIG_X>();
//     LocalTensor<TYPE_ARGMAX> argmaxLocal = argmaxBuff_.Get<TYPE_ARGMAX>();
//     Duplicate(argmaxLocal, TYPE_ARGMAX(0), Base::argmaxBufferSize_ / sizeof(TYPE_ARGMAX));
//     __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
//     __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
//     __local_mem__ TYPE_ARGMAX* argmaxAddr = (__local_mem__ TYPE_ARGMAX*)argmaxLocal.GetPhyAddr();

//     if (Base::wOutputActual_ * RATIO > Base::vlT2_) {
//         SingleRowGather(computeAddr, argmaxAddr);
//     } else if (Base::hOutputActual_ * Base::wOutputActual_ * RATIO > Base::vlT2_) {
//         MultiRowGather(computeAddr, argmaxAddr);
//     } else {
//         MultiNcGather(computeAddr, argmaxAddr);
//     }

//     Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

//     inputQue_.FreeTensor(inputLocal);
//     if constexpr (std::negation<std::is_same<TYPE_ORIG_X, float>>::value) {
//         Cast(yLocal.ReinterpretCast<TYPE_ORIG_X>(), yLocal, RoundMode::CAST_RINT, calCount);
//     }
//     Base::outputQue_.EnQue(yLocal);
//     Base::gradQue_.FreeTensor(gradLocal);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ForwardScalarCompute()
// {
//     int64_t baseBlockIdx = Base::blockIdx_ * Base::normalCoreProcessNum_ + Base::curCoreProcessNum_ - 1;
//     int64_t gradHOuter = Base::hArgmax_ / Base::hArgmaxActual_;
//     int64_t gradWOuter = Base::wArgmax_ / Base::wArgmaxActual_;
//     int64_t h_w_outer = gradHOuter * gradWOuter;
//     int64_t w_outer = gradWOuter;

//     forwardHighAxisIndex_ = baseBlockIdx / h_w_outer;
//     forwardhighAxisActual_ =
//         forwardHighAxisIndex_ == (tilingData_.highAxisOuter - 1) ? tilingData_.highAxisTail : tilingData_.highAxisInner;

//     int64_t forwardtempTail = baseBlockIdx - h_w_outer * (baseBlockIdx / h_w_outer);
//     forwardHAxisIndex_ = forwardtempTail / w_outer;
//     hOutputReal_ = Base::hArgmaxActual_;

//     forwardWAxisIndex_ = forwardtempTail - w_outer * (forwardtempTail / w_outer);
//     wOutputReal_ = Base::wArgmaxActual_;

//     wOutputActualAligned_ = CeilDivision(wOutputReal_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
//     hInputActualPad_ = (hOutputReal_ - 1) * tilingData_.hStride + (tilingData_.hKernel - 1) * tilingData_.dilationH + 1;
//     wInputActualPad_ = (wOutputReal_ - 1) * tilingData_.wStride + (tilingData_.wKernel - 1) * tilingData_.dilationW + 1;

//     wInputActualAlignedPad_ =
//         CeilDivision(wInputActualPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) * (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
//     int64_t inputPlaneSize = tilingData_.hOutput * tilingData_.wOutput;
//     highInputOffset_ = Base::highAxisIndex_ * tilingData_.highAxisInner * inputPlaneSize;
//     forwardhInputOffset_ = Base::hArgmaxActualStart_ * tilingData_.hStride * tilingData_.wOutput;
//     forwardwInputOffset_ = Base::wArgmaxActualStart_ * tilingData_.wStride;

//     if (IS_PAD) {
//         int64_t tRelBoundDistance = Base::hArgmaxActualStart_ * tilingData_.hStride - tilingData_.padH;
//         int64_t bRelBoundDistance = Base::hArgmaxActualStart_ * tilingData_.hStride +
//                                     (hOutputReal_ - 1) * tilingData_.hStride + tilingData_.hKernel -
//                                     tilingData_.hOutput - tilingData_.padH;
//         int64_t lRelBoundDistance = Base::wArgmaxActualStart_ * tilingData_.wStride - tilingData_.padW;
//         int64_t rRelBoundDistance = Base::wArgmaxActualStart_ * tilingData_.wStride +
//                                     (wOutputReal_ - 1) * tilingData_.wStride + tilingData_.hKernel -
//                                     tilingData_.wOutput - tilingData_.padW;
//         leftOffsetToInputLeft_ = lRelBoundDistance >= 0 ? 0 : -lRelBoundDistance;
//         rightOffsetToInputRight_ = rRelBoundDistance >= 0 ? rRelBoundDistance : 0;
//         topOffsetToInputTop_ = tRelBoundDistance >= 0 ? 0 : -tRelBoundDistance;
//         downOffsetToInputDown_ = bRelBoundDistance >= 0 ? bRelBoundDistance : 0;
//         hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
//         wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
//         forwardhInputOffset_ =
//             topOffsetToInputTop_ == 0 ? forwardhInputOffset_ - tilingData_.padH * tilingData_.wOutput : 0;
//         forwardwInputOffset_ = leftOffsetToInputLeft_ == 0 ? forwardwInputOffset_ - tilingData_.padW : 0;
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyIn()
// {
//     LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.AllocTensor<TYPE_ORIG_X>();
//     LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
//     int64_t xGmOffset = highInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;
//     int64_t argmaxGmOffset = Base::highAxisArgmaxOffset_ + Base::hAxisArgmaxOffset_ + Base::wAxisArgmaxOffset_;

//     DataCopyPadExtParams<TYPE_ORIG_X> paramsT1 = {false, 0, 0, 0};
//     LoopModeParams loopModeParamsT1;
//     loopModeParamsT1.loop1Size = Base::highAxisActual_;
//     loopModeParamsT1.loop1SrcStride = Base::argmaxPlaneSize_ * sizeof(TYPE_ORIG_X);
//     loopModeParamsT1.loop1DstStride = Base::hArgmaxActual_ * Base::wArgmaxAligned_ * sizeof(TYPE_ORIG_X);
//     SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
//     DataCopyExtParams copyOutParamT1 = {
//         static_cast<uint16_t>(Base::hArgmaxActual_), static_cast<uint32_t>(Base::wArgmaxActual_ * sizeof(TYPE_ORIG_X)),
//         static_cast<uint32_t>((Base::wArgmax_ - Base::wArgmaxActual_) * sizeof(TYPE_ORIG_X)), 0, 0};
//     DataCopyPad(gradLocal, Base::gradGm_[argmaxGmOffset], copyOutParamT1, paramsT1);

//     LoopModeParams loopModeParamsT2;
//     if (IS_PAD) {
//         int64_t wInputActualAlignedNoPad =
//             CeilDivision(wInputActualNoPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) * (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
//         loopModeParamsT2.loop1Size = Base::highAxisActual_;
//         loopModeParamsT2.loop1SrcStride = Base::hOutput_ * Base::wOutput_ * sizeof(TYPE_ORIG_X);
//         loopModeParamsT2.loop1DstStride = hInputActualNoPad_ * wInputActualAlignedNoPad * sizeof(TYPE_ORIG_X);
//     } else {
//         loopModeParamsT2.loop1Size = Base::highAxisActual_;
//         loopModeParamsT2.loop1SrcStride = Base::hOutput_ * Base::wOutput_ * sizeof(TYPE_ORIG_X);
//         loopModeParamsT2.loop1DstStride = hInputActualPad_ * wInputActualAlignedPad_ * sizeof(TYPE_ORIG_X);
//     }
//     SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
//     DataCopyPadExtParams<TYPE_ORIG_X> paramsT2 = {false, 0, 0, 0};
//     DataCopyExtParams copyOutParamT2;
//     if (IS_PAD) {
//         copyOutParamT2.blockCount = static_cast<uint16_t>(hInputActualNoPad_);
//         copyOutParamT2.blockLen = static_cast<uint32_t>(wInputActualNoPad_ * sizeof(TYPE_ORIG_X));
//         copyOutParamT2.srcStride = static_cast<uint32_t>((Base::wOutput_ - wInputActualNoPad_) * sizeof(TYPE_ORIG_X));
//         copyOutParamT2.dstStride = 0;
//         copyOutParamT2.rsv = 0;
//     } else {
//         copyOutParamT2.blockCount = static_cast<uint16_t>(hInputActualPad_);
//         copyOutParamT2.blockLen = static_cast<uint32_t>(wInputActualPad_ * sizeof(TYPE_ORIG_X));
//         copyOutParamT2.srcStride = static_cast<uint32_t>((Base::wOutput_ - wInputActualPad_) * sizeof(TYPE_ORIG_X));
//         copyOutParamT2.dstStride = 0;
//         copyOutParamT2.rsv = 0;
//     }
//     DataCopyPad(xLocal, xGm_[xGmOffset], copyOutParamT2, paramsT2);
//     ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
//     Base::gradQue_.EnQue(gradLocal);
//     inputQue_.EnQue(xLocal);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Process()
// {
//     if (Base::blockIdx_ >= Base::usedCoreNum_) {
//         return;
//     }

//     for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
//         Base::ScalarCompute(loopNum);
//         if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
//             Base::ProcessNoArgmaxBlock();
//             continue;
//         }
//         ForwardScalarCompute();
//         CopyIn();
//         Compute();
//         Base::CopyOut();
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlign(
//     MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, TYPE_ARGMAX left, TYPE_ARGMAX wInput,
//     TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg, int32_t ncInputOffset)
// {
//     ConvertIndexWithoutPadAlignCommon<TYPE_ARGMAX, IS_PAD>(
//         srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ProcessW(
//     __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
//     MicroAPI::RegTensor<int32_t>& indexReg, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
//     MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation, uint32_t wDilation)
// {
//     MicroAPI::RegTensor<int32_t> indexWithOffset;
//     MicroAPI::RegTensor<TYPE_ORIG_X> calcReg;
//     MicroAPI::RegTensor<int32_t> calcMaxIndexReg;
//     uint32_t maskCount = repeatElem;
//     MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
//     MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<TYPE_ORIG_X>(maskCount);
//     MicroAPI::RegTensor<TYPE_ORIG_X> maxReg;
//     MicroAPI::MaskReg neMask;
//     MicroAPI::MaskReg gtMask;
//     MicroAPI::MaskReg tmpMask;
//     MicroAPI::UnalignReg u0;

//     DuplicateNegInfReg<TYPE_ORIG_X>(maxReg);

//     MicroAPI::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);
//     MicroAPI::MaskReg allMaskT1 = MicroAPI::CreateMask<TYPE_ORIG_X, MicroAPI::MaskPattern::ALL>();
//     for (int32_t hIndex = 0; hIndex < hKernel; hIndex++) {
//         for (int32_t wIndex = 0; wIndex < wKernel; wIndex++) {
//             MicroAPI::Adds(
//                 indexWithOffset, indexReg, hOffset + hIndex * hDilation * wStrideOffset + wIndex * wDilation,
//                 allMaskU32);
//             MicroAPI::DataCopyGather(calcReg, computeAddr, indexWithOffset, gatherMask);
//             MicroAPI::Compare(neMask, calcReg, maxReg, allMaskT1);
//             MicroAPI::Select(maxReg, calcReg, maxReg, neMask);
//             MicroAPI::MaskAnd(gtMask, neMask, gatherMask, allMaskT1);
//             MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
//         }
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignNc(
//     MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, TYPE_ARGMAX left,
//     TYPE_ARGMAX wInput, TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg,
//     int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize)
// {
//     ConvertIndexWithoutPadAlignNcCommon<TYPE_ARGMAX, IS_PAD>(
//         srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset, ncOutputCount, inputNcSize);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::SingleRowGather(
//     __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
// {
//     int64_t wOutput = Base::wOutput_;
//     uint16_t highAxisActual = static_cast<uint16_t>(Base::highAxisActual_);
//     int64_t curHIndex = Base::hAxisIndex_ * Base::hOutputInner_;
//     int64_t curWIndex = Base::wAxisIndex_ * Base::wOutputInner_;
//     uint16_t hArgmaxActual = Base::hArgmaxActual_;
//     int64_t wArgmaxActual = Base::wArgmaxActual_;
//     int64_t wArgmaxAligned = Base::wArgmaxAligned_;
//     int64_t hOutputActual = Base::hOutputActual_;
//     int64_t wOutputAligned = Base::wOutputAligned_;
//     uint16_t wProBatchSize = Base::curWProBatchSize_;
//     uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
//     uint16_t computeSizeT2 = V_REG_SIZE / sizeof(TYPE_ARGMAX);
//     uint16_t repeatimes = wFullBatchCount / computeSizeT2;
//     uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * computeSizeT2;
//     uint32_t wRemainBatchCount = wRemain / wProBatchSize;
//     uint16_t wRemainTail = wRemain % wProBatchSize;

//     for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
//         uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
//         for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
//             __VEC_SCOPE__
//             {
//                 MicroAPI::RegTensor<int32_t> indexReg;
//                 MicroAPI::RegTensor<int32_t> maxIndexReg;
//                 MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();

//                 for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         uint32_t offset =
//                             (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
//                              highArgmaxOffset);
//                         GenInitial1DIndices(indexReg, wProBatchSize);
//                         MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
//                         int32_t hOffset = curHIndex * wOutput + curWIndex;
//                         ProcessW(
//                             computeAddr, hOffset, static_cast<uint16_t>(wOutput), hInputActualPad_, indexReg,
//                             Base::kernelH_, Base::kernelW_, 1, maxIndexReg, Base::dilationH_, Base::dilationW_);
//                     }
//                 }

//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     uint32_t offset =
//                         (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
//                          highArgmaxOffset);
//                     GenInitial1DIndices(indexReg, wProBatchSize);
//                     MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
//                     int32_t hOffset = curHIndex * wOutput + curWIndex;
//                     ProcessW(
//                         computeAddr, hOffset, static_cast<uint16_t>(wOutput), hInputActualPad_, indexReg,
//                         Base::kernelH_, Base::kernelW_, 1, maxIndexReg, Base::dilationH_, Base::dilationW_);
//                 }
//             }
//         }
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiRowGather(
//     __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
// {
//     int64_t wOutput = Base::wOutput_;
//     uint16_t highAxisActual = static_cast<uint16_t>(Base::highAxisActual_);
//     int64_t curHIndex = Base::hAxisIndex_ * Base::hOutputInner_;
//     int64_t curWIndex = Base::wAxisIndex_ * Base::wOutputInner_;
//     uint16_t hArgmaxActual = Base::hArgmaxActual_;
//     int64_t wArgmaxActual = Base::wArgmaxActual_;
//     int64_t wArgmaxAligned = Base::wArgmaxAligned_;
//     int64_t hOutputActual = Base::hOutputActual_;
//     int64_t wOutputAligned = Base::wOutputAligned_;
//     uint16_t hProBatchSize = Base::curHProBatchSize_;
//     uint16_t wProBatchSize = Base::curWProBatchSize_;
//     uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
//     uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
//     uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(TYPE_ARGMAX));
//     uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;

//     for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
//         uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;

//         __VEC_SCOPE__
//         {
//             MicroAPI::RegTensor<int32_t> indexReg;
//             MicroAPI::RegTensor<int32_t> maxIndexReg;
//             MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
//             for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
//                 for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         TYPE_ARGMAX offset =
//                             (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
//                              hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
//                         GenInitial2DIndices(indexReg, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount);
//                         MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
//                         int32_t hOffset = curHIndex * wOutput + curWIndex;
//                         ProcessW(
//                             computeAddr, hOffset, static_cast<uint16_t>(wOutput), hInputActualPad_, indexReg,
//                             Base::kernelH_, Base::kernelW_, 1, maxIndexReg, Base::dilationH_, Base::dilationW_);
//                     }
//                 }
//             }
//         }
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiNcGather(
//     __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
// {
//     int64_t wOutput = Base::wOutput_;
//     uint16_t highAxisActual = static_cast<uint16_t>(Base::highAxisActual_);
//     int64_t curHIndex = Base::hAxisIndex_ * Base::hOutputInner_;
//     int64_t curWIndex = Base::wAxisIndex_ * Base::wOutputInner_;
//     uint16_t hArgmaxActual = Base::hArgmaxActual_;
//     int64_t wArgmaxActual = Base::wArgmaxActual_;
//     int64_t wArgmaxAligned = Base::wArgmaxAligned_;
//     int64_t hOutputActual = Base::hOutputActual_;
//     int64_t wOutputAligned = Base::wOutputAligned_;
//     uint16_t hProBatchSize = Base::curHProBatchSize_;
//     uint16_t wProBatchSize = Base::curWProBatchSize_;
//     uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
//     uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
//     uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(TYPE_ARGMAX));
//     uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;

//     for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
//         uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;

//         __VEC_SCOPE__
//         {
//             MicroAPI::RegTensor<int32_t> indexReg;
//             MicroAPI::RegTensor<int32_t> maxIndexReg;
//             MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();

//             for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
//                 for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         TYPE_ARGMAX offset =
//                             (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
//                              hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
//                         GenInitial3DIndices(
//                             indexReg, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount, hArgmaxActual,
//                             wArgmaxAligned);
//                         MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
//                         int32_t hOffset = curHIndex * wOutput + curWIndex;
//                         ProcessW(
//                             computeAddr, hOffset, static_cast<uint16_t>(wOutput), hInputActualPad_, indexReg,
//                             Base::kernelH_, Base::kernelW_, 1, maxIndexReg, Base::dilationH_, Base::dilationW_);
//                     }
//                 }
//             }
//         }
//     }
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupBufferNegInf(
//     __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
// {
//     DupBufferNegInfCommon<TYPE_ORIG_X>(dstAddr, repeatElm, loop, tail);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyToCalcBuffer(
//     __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
//     uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride,
//     uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset)
// {
//     CopyToCalcBuffer2DCommon<TYPE_ORIG_X>(
//         dstAddr, srcAddr, batch, rows, loopCols, tailCols, repeatElm, srcBatchStride, srcRowStride, dstBatchStride,
//         dstRowStride, dstRowOffset, dstColOffset);
// }

// template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void PoolGradNCHWSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupAndCopyToCalcBuffer(
//     __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr)
// {
//     uint32_t wInputPadActualAlign =
//         CeilDivision(wInputActualPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
//     uint16_t hPad = topOffsetToInputTop_;
//     uint16_t wPad = leftOffsetToInputLeft_;
//     uint16_t hRows = hInputActualNoPad_;
//     uint16_t wCols = wInputActualNoPad_;
//     uint16_t highAxis = Base::highAxisActual_;
//     uint32_t srcBatchStride =
//         hInputActualNoPad_ * CeilDivision(wInputActualNoPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
//     uint32_t dstBatchStride = (hRows + hPad + downOffsetToInputDown_) * wInputPadActualAlign;
//     uint32_t srcRowStride = CeilDivision(wInputActualNoPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
//     uint32_t dstRowStride = wInputPadActualAlign;
//     uint32_t repeatElm = MAX_DATA_NUM_IN_ONE_BLOCK;
//     uint16_t loopCols = wCols / repeatElm;
//     uint16_t tailCols = wCols % repeatElm;

//     DupBufferNegInf(
//         dstAddr, repeatElm, highAxis * (hRows + hPad + downOffsetToInputDown_) * (wInputPadActualAlign / repeatElm),
//         repeatElm);
//     CopyToCalcBuffer(
//         dstAddr, srcAddr, highAxis, hRows, loopCols, tailCols, repeatElm, srcBatchStride, srcRowStride, dstBatchStride,
//         dstRowStride, hPad, wPad);
// }

// } // namespace MaxPoolGradNCHWSmallKernelNameSpace
// #endif // MAX_POOL_GRAD_SMALL_KERNEL_H
