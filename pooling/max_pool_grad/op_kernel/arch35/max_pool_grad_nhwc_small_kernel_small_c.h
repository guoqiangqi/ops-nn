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
 * \file max_pool_grad_nhwc_small_kernel_small_c.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SMALL_C_H_
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SMALL_C_H_

#include "max_pool_grad_nhwc_small_kernel.h"
#include "../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_nhwc_merge_wc_kernel_common.h"
#include "../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_nhwc_merge_hwc_kernel_common.h"
#include "../../max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_base.h"

namespace MaxPoolGradNHWCSmallKernelNameSpace {
using namespace AscendC;
using namespace MaxPoolGradWithArgmaxNHWCNameSpace;

constexpr int64_t SC_DOUBLE = 2;

constexpr MicroAPI::CastTrait scCastTraitU32U16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// ============================================================================
// Forward gather implementation for Small C (adapted from MaxPoolWithArgMaxGatherImpl)
// Writes argmax to UB argmaxAddr instead of queue. Argmax format: (H*wInput+W)*cInput+C
// ============================================================================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPoolGradForwardGatherImpl(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, uint16_t kH, uint16_t kW, uint32_t rowStrideInUb,
    uint16_t alignedC, int32_t gatherIndexOffset, MicroAPI::RegTensor<uint32_t>& gatherStartIdx, int32_t count,
    MicroAPI::RegTensor<T2>& argmaxHStart, MicroAPI::RegTensor<T2>& argmaxWStart, T2 argmaxHOffset, T2 argmaxWOffset,
    MicroAPI::RegTensor<uint32_t>& scatterStartIdx, int32_t scatterOffset, int32_t padH, int32_t padW, int32_t wInput,
    MicroAPI::RegTensor<T2>& argmaxCStart, int32_t cInput)
{
    MicroAPI::RegTensor<T1> vd0;
    MicroAPI::RegTensor<T1> vd1;
    MicroAPI::RegTensor<uint32_t> gatherIndexReg;
    MicroAPI::RegTensor<uint32_t> scatterIndexReg;
    MicroAPI::RegTensor<uint16_t> gatherIdxU16Reg;

    MicroAPI::RegTensor<T2> argmaxUpdateHVreg;
    MicroAPI::RegTensor<T2> argmaxUpdateWVreg;
    MicroAPI::RegTensor<T2> argmaxHRes;
    MicroAPI::RegTensor<T2> argmaxWRes;

    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg gtMaskT2;
    MicroAPI::MaskReg gtMaskT4;

    DuplicateLowestReg<T1>(vd0);

    uint32_t numU32 = count;
    uint32_t numT1 = count;
    uint32_t numT2 = count;

    MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(numT1);
    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(numT2);
    MicroAPI::MaskReg computeU32 = MicroAPI::UpdateMask<uint32_t>(numU32);

    MicroAPI::Adds(argmaxHRes, argmaxHStart, argmaxHOffset, computeT2);
    MicroAPI::Adds(argmaxWRes, argmaxWStart, argmaxWOffset, computeT2);

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * rowStrideInUb;
        T2 argmaxHKernelOffset = hIdx + argmaxHOffset;

        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            int32_t wKernelOffset = wIdx * alignedC;
            T2 argmaxWKernelOffset = wIdx + argmaxWOffset;

            int32_t gatherIndexOffsetTotal = gatherIndexOffset + hKernelOffset + wKernelOffset;
            MicroAPI::Adds(gatherIndexReg, gatherStartIdx, gatherIndexOffsetTotal, computeU32);

            if constexpr (std::is_same<T1, float>::value) {
                MicroAPI::DataCopyGather(vd1, xAddr, gatherIndexReg, computeT1);
            } else {
                MicroAPI::Cast<uint16_t, uint32_t, scCastTraitU32U16>(gatherIdxU16Reg, gatherIndexReg, computeU32);
                MicroAPI::Pack(gatherIdxU16Reg, (MicroAPI::RegTensor<uint32_t>&)gatherIdxU16Reg);
                MicroAPI::DataCopyGather(vd1, xAddr, gatherIdxU16Reg, computeT1);
            }

            MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vd1, vd0, computeT1);

            MicroAPI::Adds(argmaxUpdateHVreg, argmaxHStart, argmaxHKernelOffset, computeT2);
            MicroAPI::Adds(argmaxUpdateWVreg, argmaxWStart, argmaxWKernelOffset, computeT2);
            if constexpr (sizeof(T2) / sizeof(T1) == 1) {
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMask);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMask);
            } else if constexpr (sizeof(T2) / sizeof(T1) == SC_DOUBLE) {
                MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT2);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT2);
            } else {
                MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT4);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT4);
            }
            MicroAPI::Select(vd0, vd1, vd0, gtMask);
        }
    }

    if constexpr (IS_PAD == 1) {
        MicroAPI::Adds(argmaxHRes, argmaxHRes, -padH, computeT2);
        MicroAPI::Adds(argmaxWRes, argmaxWRes, -padW, computeT2);

        MicroAPI::MaskReg hMask;
        MicroAPI::MaskReg wMask;
        MicroAPI::RegTensor<T2> argmaxZero;
        MicroAPI::Duplicate(argmaxZero, 0);

        MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxHRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxHRes, argmaxHRes, argmaxZero, hMask);
        MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxWRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxWRes, argmaxWRes, argmaxZero, wMask);
    }

    // Combine: argmax = (H * wInput + W) * cInput + C
    MicroAPI::RegTensor<T2> argmaxRes;
    MicroAPI::Muls(argmaxRes, argmaxHRes, wInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxWRes, computeT2);
    MicroAPI::Muls(argmaxRes, argmaxRes, cInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxCStart, computeT2);

    // Scatter argmax to UB
    MicroAPI::Adds(scatterIndexReg, scatterStartIdx, scatterOffset, computeU32);
    MicroAPI::DataCopyScatter(argmaxAddr, argmaxRes, scatterIndexReg, computeT2);
}

// ============================================================================
// MaxPoolGradNHWCSmallKernelSmallC class
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD = 0, uint32_t IS_CHECK_RANGE = 0>
class MaxPoolGradNHWCSmallKernelSmallC : public MaxPoolGradNHWCSmallKernel<T1, T2, IS_PAD, IS_CHECK_RANGE> {
public:
    __aicore__ inline MaxPoolGradNHWCSmallKernelSmallC(
        TPipe* pipe, const MaxPoolGradNHWCSmallKernelTilingData* __restrict tiling)
        : MaxPoolGradNHWCSmallKernel<T1, T2, IS_PAD, IS_CHECK_RANGE>(pipe, tiling){};

    __aicore__ inline void SmallCProcess();
    __aicore__ inline void SmallCCompute();

    // Forward gather methods
    __aicore__ inline void ForwardComputeSingleRow(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardComputeMultiRow(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardComputeMultiBatch(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);

    // Backward scatter methods
    __aicore__ inline void BackwardComputeMergeWC(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void BackwardComputeMergeHWC(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);

    constexpr static uint32_t V_REG_SIZE = GetVRegSize();
};

// ============================================================================
// SmallCProcess — replaces Process() for small C path
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::SmallCProcess()
{
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }

    int64_t curCoreProcessNum =
        (this->blockIdx_ + 1 == this->usedCoreNum_) ? this->tailCoreProcessNum_ : this->normalCoreProcessNum_;

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum; loopNum++) {
        this->ScalarCompute(loopNum);
        if (this->hArgmaxActual_ <= 0 || this->wArgmaxActual_ <= 0) {
            this->ProcessNoArgmaxBlock();
            continue;
        }
        this->CopyInX1();
        this->CopyInGrad();
        SmallCCompute();
        this->CopyOut();
    }
}

// ============================================================================
// SmallCCompute — forward gather + backward scatter with mode selection
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::SmallCCompute()
{
    // Forward phase: compute argmax from x1
    LocalTensor<T1> xLocal = this->inputQue_.template DeQue<T1>();
    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();

    if constexpr (IS_PAD == 1) {
        this->FillPadNegVF(xAddr);
    }

    LocalTensor<T2> argmaxLocal = this->argmaxBuf_.template Get<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    uint16_t repeatElm = V_REG_SIZE / sizeof(T2);

    if (repeatElm >= SC_DOUBLE * this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_) {
        ForwardComputeMultiBatch(xAddr, argmaxAddr);
    } else if (repeatElm >= SC_DOUBLE * this->wArgmaxActual_ * this->cInput_) {
        ForwardComputeMultiRow(xAddr, argmaxAddr);
    } else {
        ForwardComputeSingleRow(xAddr, argmaxAddr);
    }

    this->inputQue_.template FreeTensor(xLocal);

    // Backward phase: scatter grad using argmax
    LocalTensor<T1> gradLocal = this->gradQue_.template DeQue<T1>();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();

    uint32_t calcCount = static_cast<uint32_t>(this->outputBufferSize_) / sizeof(computeType);
    LocalTensor<computeType> yLocal = this->outputQue_.template AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calcCount);
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();

    LocalTensor<uint32_t> helpTensor = this->helpBuf_.template Get<uint32_t>();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    if (repeatElm >= SC_DOUBLE * this->wArgmaxActual_ * this->cInput_) {
        // MultiRow or MultiBatch both use merge HWC backward
        BackwardComputeMergeHWC(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else {
        BackwardComputeMergeWC(yAddr, gradAddr, argmaxAddr, helpAddr);
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.template ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calcCount);
    }

    this->outputQue_.template EnQue(yLocal);
    this->gradQue_.template FreeTensor(gradLocal);
}

// ============================================================================
// ForwardComputeSingleRow — merge W*C, iterate over N and H
// Adapted from MaxPoolWithArgmaxSmallC::ComputeSingleRow
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::ForwardComputeSingleRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    uint16_t wStride = static_cast<uint16_t>(this->wStride_);
    int32_t padH = static_cast<int32_t>(this->padH_);
    int32_t padW = static_cast<int32_t>(this->padW_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    int32_t cInput = static_cast<int32_t>(this->cInput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(this->wArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputAligned_);

    uint16_t loopN = static_cast<uint16_t>(this->nOutputActual_);
    uint16_t loopH = static_cast<uint16_t>(this->hArgmaxActual_);

    constexpr uint32_t repeatElm = V_REG_SIZE / sizeof(T2);
    uint16_t wFactor = repeatElm / this->cInput_;
    wFactor = wFactor > this->wArgmaxActual_ ? static_cast<uint16_t>(this->wArgmaxActual_) : wFactor;
    uint16_t loopW = static_cast<uint16_t>(this->wArgmaxActual_ / wFactor);
    uint16_t tailW = static_cast<uint16_t>(this->wArgmaxActual_ - loopW * wFactor);

    int32_t hInputActualAmend = static_cast<int32_t>(this->hInputActualPad_);
    int32_t wInputActualAmend = static_cast<int32_t>(this->wInputActualPad_);
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * alignedC;

    int64_t wBlockArgmaxOffset = this->wArgmaxActualStart_ * this->wStride_;
    int64_t hBlockArgmaxOffset = this->hArgmaxActualStart_ * this->hStride_;

    uint32_t oneLoopStrideH = static_cast<uint32_t>(hStride * wInputActualAmend * alignedC);
    uint32_t oneLoopStrideW = static_cast<uint32_t>(wStride * wFactor * alignedC);
    uint32_t oneLoopElements = static_cast<uint32_t>(wFactor * this->cInput_);
    uint32_t tailLoopElements = tailW * this->cInput_;

    uint32_t oneNOutScatterElements = static_cast<uint32_t>(this->hArgmaxActual_ * this->wArgmaxActual_ * alignedC);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * alignedC);

    int32_t num1D = this->cInput_;
    int32_t rate2D = wStride * alignedC;
    int32_t argmaxNum1D = this->cInput_;
    T2 argmaxRate2D = this->wStride_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = alignedC;

    for (uint16_t nIdx = 0; nIdx < loopN; nIdx++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> gatherStartIdx;
            MicroAPI::RegTensor<T2> argmaxHStart;
            MicroAPI::RegTensor<T2> argmaxWStart;
            MicroAPI::RegTensor<T2> argmaxCStart;
            MicroAPI::RegTensor<uint32_t> scatterStartIdx;
            MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

            GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatherStartIdx, rate2D, num1D);
            GenGatterIndex2D<T2>(argmaxCStart, 0, static_cast<T2>(argmaxNum1D));
            GenGatterIndex2D<T2>(argmaxWStart, argmaxRate2D, static_cast<T2>(argmaxNum1D), 0);
            MicroAPI::Duplicate(argmaxHStart, 0);
            GenGatterIndex2D<int32_t>(
                (MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

            MicroAPI::Adds(gatherStartIdx, gatherStartIdx, nIdx * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterStartIdx, scatterStartIdx, nIdx * oneNOutScatterElements, maskAllU32);

            for (uint16_t i = 0; i < loopH; i++) {
                int32_t hOffset = i * oneLoopStrideH;
                T2 argmaxHOffset = i * hStride + hBlockArgmaxOffset;

                for (uint16_t j = 0; j < loopW; j++) {
                    int32_t wOffset = j * oneLoopStrideW;
                    T2 argmaxWOffset = j * wStride * wFactor + wBlockArgmaxOffset;
                    int32_t gatherIndexOffset = hOffset + wOffset;
                    int32_t scatterOffset = (j * wFactor + i * wArgmaxActual) * alignedC;

                    MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
                        xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherStartIdx,
                        oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterStartIdx,
                        scatterOffset, padH, padW, wInput, argmaxCStart, cInput);
                }

                // tail w
                int32_t wOffset = loopW * oneLoopStrideW;
                T2 argmaxWOffset = loopW * wStride * wFactor + wBlockArgmaxOffset;
                int32_t gatherIndexOffset = hOffset + wOffset;
                int32_t scatterOffset = (loopW * wFactor + i * wArgmaxActual) * alignedC;

                MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherStartIdx,
                    tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterStartIdx,
                    scatterOffset, padH, padW, wInput, argmaxCStart, cInput);
            }
        }
    }
}

// ============================================================================
// ForwardComputeMultiRow — merge H*W*C, iterate over N
// Adapted from MaxPoolWithArgmaxSmallC::ComputeMultiRow
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::ForwardComputeMultiRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    int32_t padH = static_cast<int32_t>(this->padH_);
    int32_t padW = static_cast<int32_t>(this->padW_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    int32_t cInput = static_cast<int32_t>(this->cInput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(this->wArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputAligned_);

    uint16_t loopN = static_cast<uint16_t>(this->nOutputActual_);
    constexpr uint32_t repeatElm = V_REG_SIZE / sizeof(T2);
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (this->wArgmaxActual_ * this->cInput_));
    hFactor = hFactor > this->hArgmaxActual_ ? static_cast<uint16_t>(this->hArgmaxActual_) : hFactor;
    uint16_t loopH = static_cast<uint16_t>(this->hArgmaxActual_ / hFactor);
    uint16_t tailH = static_cast<uint16_t>(this->hArgmaxActual_ - loopH * hFactor);

    int32_t hInputActualAmend = static_cast<int32_t>(this->hInputActualPad_);
    int32_t wInputActualAmend = static_cast<int32_t>(this->wInputActualPad_);
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * alignedC;

    int64_t wBlockArgmaxOffset = this->wArgmaxActualStart_ * this->wStride_;
    int64_t hBlockArgmaxOffset = this->hArgmaxActualStart_ * this->hStride_;

    uint32_t oneLoopStrideH = static_cast<uint32_t>(hFactor * this->hStride_ * wInputActualAmend * alignedC);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * this->wArgmaxActual_ * this->cInput_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * this->wArgmaxActual_ * this->cInput_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * alignedC);
    uint32_t oneNOutScatterElements = static_cast<uint32_t>(this->hArgmaxActual_ * this->wArgmaxActual_ * alignedC);

    int32_t num1D = this->cInput_;
    int32_t rate2D = this->wStride_ * alignedC;
    int32_t num2D = this->wArgmaxActual_ * this->cInput_;
    int32_t rate3D = this->hStride_ * wInputActualAmend * alignedC;
    T2 argmaxNum1D = this->cInput_;
    T2 argMaxRate2D = this->wStride_;
    T2 argMaxNum2D = this->wArgmaxActual_ * this->cInput_;
    T2 argHRate3D = this->hStride_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = alignedC;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatherStartIdx;
        MicroAPI::RegTensor<uint32_t> gatherNStartIdx;
        MicroAPI::RegTensor<T2> argmaxCStart;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatherStartIdx, rate3D, num2D, rate2D, num1D);
        GenGatterIndex3D<T2>(argmaxCStart, 0, argMaxNum2D, 0, argmaxNum1D);
        GenGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        GenGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        for (uint16_t nIdx = 0; nIdx < loopN; nIdx++) {
            MicroAPI::Adds(gatherNStartIdx, gatherStartIdx, nIdx * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdx * oneNOutScatterElements, maskAllU32);

            for (uint16_t j = 0; j < loopH; j++) {
                int32_t gatherIndexOffset = j * oneLoopStrideH;
                T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = j * hFactor * wArgmaxActual * alignedC;

                MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherNStartIdx,
                    oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                    scatterOffset, padH, padW, wInput, argmaxCStart, cInput);
            }

            // tail H
            int32_t gatherIndexOffset = loopH * oneLoopStrideH;
            T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopH * hFactor * wArgmaxActual * alignedC;

            MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherNStartIdx,
                tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, padH, padW, wInput, argmaxCStart, cInput);
        }
    }
}

// ============================================================================
// ForwardComputeMultiBatch — merge N*H*W*C
// Adapted from MaxPoolWithArgmaxSmallC::ComputeMultiBatch
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::ForwardComputeMultiBatch(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(this->hKernel_);
    uint16_t kW = static_cast<uint16_t>(this->wKernel_);
    uint16_t hStride = static_cast<uint16_t>(this->hStride_);
    int32_t padH = static_cast<int32_t>(this->padH_);
    int32_t padW = static_cast<int32_t>(this->padW_);
    int32_t wInput = static_cast<int32_t>(this->wInput_);
    int32_t cInput = static_cast<int32_t>(this->cInput_);
    uint16_t alignedC = static_cast<uint16_t>(this->cOutputAligned_);

    constexpr uint16_t repeatElm = V_REG_SIZE / sizeof(T2);
    uint16_t nFactor = static_cast<uint16_t>(repeatElm / (this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_));
    nFactor = nFactor > this->nOutputActual_ ? static_cast<uint16_t>(this->nOutputActual_) : nFactor;
    uint16_t loopN = static_cast<uint16_t>(this->nOutputActual_ / nFactor);
    uint16_t tailN = static_cast<uint16_t>(this->nOutputActual_ - loopN * nFactor);

    int32_t hInputActualAmend = static_cast<int32_t>(this->hInputActualPad_);
    int32_t wInputActualAmend = static_cast<int32_t>(this->wInputActualPad_);
    int32_t ubNumHWC = hInputActualAmend * wInputActualAmend * alignedC;

    int64_t wBlockArgmaxOffset = this->wArgmaxActualStart_ * this->wStride_;
    int64_t hBlockArgmaxOffset = this->hArgmaxActualStart_ * this->hStride_;

    uint32_t oneLoopElements =
        static_cast<uint32_t>(nFactor * this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_);
    uint32_t tailLoopElements =
        static_cast<uint32_t>(tailN * this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * alignedC);
    uint32_t oneNOutScatterElements = static_cast<uint32_t>(this->hArgmaxActual_ * this->wArgmaxActual_ * alignedC);

    int32_t num1D = this->cInput_;
    int32_t rate2D = this->wStride_ * alignedC;
    int32_t num2D = this->wArgmaxActual_ * this->cInput_;
    int32_t rate3D = this->hStride_ * wInputActualAmend * alignedC;
    int32_t num3D = this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_;
    int32_t rate4D = hInputActualAmend * wInputActualAmend * alignedC;

    T2 argNum1D = this->cInput_;
    T2 argRate2D = this->wStride_;
    T2 argNum2D = this->wArgmaxActual_ * this->cInput_;
    T2 argNum3D = this->hArgmaxActual_ * this->wArgmaxActual_ * this->cInput_;
    int32_t scatterIdxNum1D = this->cInput_;
    int32_t scatterIdxRate2D = alignedC;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatherStartIdx;
        MicroAPI::RegTensor<uint32_t> gatherNStartIdx;
        MicroAPI::RegTensor<T2> argmaxCStart;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex4D<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)gatherStartIdx, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        GenGatterIndex4D<T2>(argmaxCStart, 0, argNum3D, 0, argNum2D, 0, argNum1D);
        GenGatterIndex4D<T2>(argmaxWStart, 0, argNum3D, 0, argNum2D, argRate2D, argNum1D, 0);
        GenGatterIndex3D<T2>(argmaxHStart, 0, argNum3D, static_cast<T2>(hStride), argNum2D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        for (uint16_t nIdx = 0; nIdx < loopN; nIdx++) {
            MicroAPI::Adds(gatherNStartIdx, gatherStartIdx, nIdx * nFactor * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdx * nFactor * oneNOutScatterElements, maskAllU32);

            int32_t gatherIndexOffset = 0;
            T2 argmaxHOffset = hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = 0;

            MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherNStartIdx, oneLoopElements,
                argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padH, padW,
                wInput, argmaxCStart, cInput);
        }

        // tail N
        MicroAPI::Adds(gatherNStartIdx, gatherStartIdx, loopN * nFactor * ubNumHWC, maskAllU32);
        MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, loopN * nFactor * oneNOutScatterElements, maskAllU32);

        int32_t gatherIndexOffset = 0;
        T2 argmaxHOffset = hBlockArgmaxOffset;
        T2 argmaxWOffset = wBlockArgmaxOffset;
        int32_t scatterOffset = 0;

        MaxPoolGradForwardGatherImpl<T1, T2, IS_PAD>(
            xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatherIndexOffset, gatherNStartIdx, tailLoopElements,
            argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padH, padW,
            wInput, argmaxCStart, cInput);
    }
}

// ============================================================================
// BackwardComputeMergeWC — merge W*C backward scatter
// Adapted from ConCMergeWProcVF but reads argmax from UB argmaxBuf_
// Key adaptations:
//   - Uses wInput_ for wOutputConstReg (argmax HW decomposition uses input space)
//   - curHStart_/curWStart_ as tile start in y output space
//   - cInput_ as the cOutput param for TransHWC2HW (argmax format: (H*wInput+W)*cInput+C)
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::BackwardComputeMergeWC(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = this->wInput_;
    uint16_t cOutputActual = static_cast<uint16_t>(this->cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(this->cOutputAligned_);

    uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
    int64_t wOutputActual = this->wOutputActual_;
    int64_t hOutputActual = this->hOutputActual_;

    int64_t curHIndex = this->curHStart_;
    int64_t curWIndex = this->curWStart_;
    int64_t wArgmaxActual = this->wArgmaxActual_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(this->hArgmaxActual_);

    uint16_t hProBatchSize = static_cast<uint16_t>(this->curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(this->curWProBatchSize_);
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

    uint16_t repeatimes = wFullBatchCount / concurrencyCount;
    uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * concurrencyCount;
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;

    uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> initialRegIndex;
        GenInitial3DIndices(
            (MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
            wFullBatchCount, cOutputActual, cOutputAligned);
        MicroAPI::MaskReg allMask = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T2> wOutputConstReg;
            MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            MicroAPI::RegTensor<uint32_t> initialRegIndex;
            MicroAPI::RegTensor<uint32_t> parallelRegIndex;

            MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::DataCopy(initialRegIndex, helpAddr);
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<T2> wOutputConstReg;
                MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

                MicroAPI::RegTensor<uint32_t> initialRegIndex;
                MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
                MicroAPI::DataCopy(initialRegIndex, helpAddr);
                // batch mask
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> wOutputConstReg;
        MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

        MicroAPI::RegTensor<uint32_t> initialRegIndex;
        MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::DataCopy(initialRegIndex, helpAddr);

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                 repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;
                    MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}

// ============================================================================
// BackwardComputeMergeHWC — merge H*W*C backward scatter
// Adapted from ConCMergeHWProcVF but reads argmax from UB argmaxBuf_
// Key adaptations:
//   - Uses wInput_ for wOutputConstReg
//   - curHStart_/curWStart_ as tile start in y output space
//   - cInput_ as the cOutput param for TransHWC2HW
// ============================================================================
template <typename T1, typename T2, uint32_t IS_PAD, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCSmallKernelSmallC<T1, T2, IS_PAD, IS_CHECK_RANGE>::BackwardComputeMergeHWC(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
    int64_t hOutputActual = this->hOutputActual_;
    int64_t wOutputActual = this->wOutputActual_;

    int64_t curHIndex = this->curHStart_;
    int64_t curWIndex = this->curWStart_;

    uint16_t hArgmaxActual = static_cast<uint16_t>(this->hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(this->wArgmaxActual_);
    uint16_t cOutputActual = static_cast<uint16_t>(this->cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(this->cOutputAligned_);

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

    uint16_t hProBatchSize = static_cast<uint16_t>(this->curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(this->curWProBatchSize_);

    int64_t wOutput = this->wInput_;

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

    uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
    uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = wFullBatchCount * cOutputActual;
    uint32_t mask5 = 1 * cOutputActual;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> initialRegIndex;
        MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        GenInitial3DIndices(
            (MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
            wFullBatchCount, cOutputActual, cOutputAligned);
        Gen3DIndexOne(
            (MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual, cOutputActual,
            cOutputAligned);

        MicroAPI::MaskReg allMask = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
        MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> wOutputConstReg;
        MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

        MicroAPI::RegTensor<uint32_t> initialRegIndex;
        MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::DataCopy(initialRegIndex, helpAddr);
        MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                     hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                        cOutputAligned +
                                    nArgmaxOffset;
                        MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                     hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> wOutputConstReg;
        MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

        MicroAPI::RegTensor<uint32_t> initialRegIndex;
        MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::DataCopy(initialRegIndex, helpAddr);
        MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            // Tail rows: complete hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
            // Tail rows: scattered hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxActual + hRemainBatchCount * hProBatchSize * wArgmaxActual +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                            cOutputAligned +
                        nArgmaxOffset;

                    MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                 hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T2, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}

} // namespace MaxPoolGradNHWCSmallKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SMALL_C_H_