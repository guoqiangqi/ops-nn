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
 * \file max_pool3d_grad_ndhwc_kernel.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool3d_grad_small_kernel_gather.h"
#include "max_pool3d_grad_small_kernel_scatter.h"
#include "max_pool3d_grad_struct.h"

namespace MaxPool3DGradNDHWCKernelNameSpace {
using namespace AscendC;
using namespace MaxPool3DSmallKernelNameSpace;

constexpr uint32_t QUE_BUFFER = 2;
constexpr int64_t HELPER_BUFFER_SIZE = platform::GetVRegSize() * 5;

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3dWithArgMaxGatherImpl(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, uint16_t kD, uint16_t kH, uint16_t kW,
    uint32_t rowStrideInUb, uint32_t planeStrideInUb, uint16_t alignedC, int32_t gatterIndexOffset,
    MicroAPI::RegTensor<uint32_t>& gatterStartIdx, int32_t count, MicroAPI::RegTensor<T2>& argmaxDStart,
    MicroAPI::RegTensor<T2>& argmaxHStart, MicroAPI::RegTensor<T2>& argmaxWStart, T2 argmaxDOffset, T2 argmaxHOffset,
    T2 argmaxWOffset, MicroAPI::RegTensor<uint32_t>& scatterStartIdx, int32_t scatterOffset, int32_t padD, int32_t padH,
    int32_t padW, int32_t hwInput, int32_t wInput)
{
    MicroAPI::RegTensor<T1> vd0;
    MicroAPI::RegTensor<T1> vd1;
    MicroAPI::RegTensor<uint32_t> gatterIndexReg;
    MicroAPI::RegTensor<uint32_t> scatterIndexReg;
    MicroAPI::RegTensor<uint16_t> gatterIdxU16Reg;
    MicroAPI::RegTensor<uint16_t> scatterIdxU16Reg;

    MicroAPI::RegTensor<T2> argmaxUpdateDVreg;
    MicroAPI::RegTensor<T2> argmaxUpdateHVreg;
    MicroAPI::RegTensor<T2> argmaxUpdateWVreg;
    MicroAPI::RegTensor<T2> argmaxDRes;
    MicroAPI::RegTensor<T2> argmaxHRes;
    MicroAPI::RegTensor<T2> argmaxWRes;
    MicroAPI::RegTensor<T2> neg1Res;

    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg gtMaskT2;
    MicroAPI::MaskReg gtMaskT4;

    SetNegInfReg<T1>(vd0);
    MicroAPI::Duplicate(neg1Res, (T2)(-1));

    uint32_t numU32 = count;
    uint32_t numU16 = count;
    uint32_t numT1 = count;
    uint32_t numT2 = count;

    MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(numT1);
    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(numT2);
    MicroAPI::MaskReg computeU32 = MicroAPI::UpdateMask<uint32_t>(numU32);
    MicroAPI::MaskReg computeU16 = MicroAPI::UpdateMask<uint16_t>(numU16);
    MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg flagMask = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALLF>();

    MicroAPI::Adds(argmaxDRes, argmaxDStart, argmaxDOffset, computeT2);
    MicroAPI::Adds(argmaxHRes, argmaxHStart, argmaxHOffset, computeT2);
    MicroAPI::Adds(argmaxWRes, argmaxWStart, argmaxWOffset, computeT2);

    for (uint16_t dIdx = 0; dIdx < kD; dIdx++) {
        int32_t dKernelOffset = dIdx * planeStrideInUb;
        T2 argmaxDKernelOffset = dIdx + argmaxDOffset;

        for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
            int32_t hKernelOffset = hIdx * rowStrideInUb;
            T2 argmaxHKernelOffset = hIdx + argmaxHOffset;

            for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
                int32_t wKernelOffset = wIdx * alignedC;
                T2 argmaxWKernelOffset = wIdx + argmaxWOffset;

                int32_t gatterIndexOffsetTotal = gatterIndexOffset + dKernelOffset + hKernelOffset + wKernelOffset;
                MicroAPI::Adds(gatterIndexReg, gatterStartIdx, gatterIndexOffsetTotal, computeU32);

                if constexpr (std::is_same<T1, float>::value) {
                    MicroAPI::DataCopyGather(vd1, xAddr, gatterIndexReg, computeT1);
                } else {
                    MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(gatterIdxU16Reg, gatterIndexReg, computeU32);
                    MicroAPI::Pack(gatterIdxU16Reg, (MicroAPI::RegTensor<uint32_t>&)gatterIdxU16Reg);
                    MicroAPI::DataCopyGather(vd1, xAddr, gatterIdxU16Reg, computeT1);
                }

                MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vd1, vd0, computeT1);

                MicroAPI::Adds(argmaxUpdateDVreg, argmaxDStart, argmaxDKernelOffset, computeT2);
                MicroAPI::Adds(argmaxUpdateHVreg, argmaxHStart, argmaxHKernelOffset, computeT2);
                MicroAPI::Adds(argmaxUpdateWVreg, argmaxWStart, argmaxWKernelOffset, computeT2);
                if constexpr (sizeof(T2) / sizeof(T1) == 1) {
                    MicroAPI::Select(argmaxDRes, argmaxUpdateDVreg, argmaxDRes, gtMask);
                    MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMask);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMask);
                    MicroAPI::MaskOr(flagMask, flagMask, gtMask, computeT2);
                } else if constexpr (sizeof(T2) / sizeof(T1) == DOUBLE) {
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::Select(argmaxDRes, argmaxUpdateDVreg, argmaxDRes, gtMaskT2);
                    MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT2);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT2);
                    MicroAPI::MaskOr(flagMask, flagMask, gtMaskT2, computeT2);
                } else {
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                    MicroAPI::Select(argmaxDRes, argmaxUpdateDVreg, argmaxDRes, gtMaskT4);
                    MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT4);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT4);
                    MicroAPI::MaskOr(flagMask, flagMask, gtMaskT4, computeT2);
                }
                MicroAPI::Select(vd0, vd1, vd0, gtMask);
            }
        }
    }

    if constexpr (IS_PAD == 1) {
        // 修正argmax
        MicroAPI::Adds(argmaxDRes, argmaxDRes, -padD, computeT2);
        MicroAPI::Adds(argmaxHRes, argmaxHRes, -padH, computeT2);
        MicroAPI::Adds(argmaxWRes, argmaxWRes, -padW, computeT2);

        MicroAPI::MaskReg dMask;
        MicroAPI::MaskReg hMask;
        MicroAPI::MaskReg wMask;
        MicroAPI::RegTensor<T2> argmaxZero;
        MicroAPI::Duplicate(argmaxZero, 0);

        MicroAPI::Compare<T2, CMPMODE::GE>(dMask, argmaxDRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxDRes, argmaxDRes, argmaxZero, dMask);
        MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxHRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxHRes, argmaxHRes, argmaxZero, hMask);
        MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxWRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxWRes, argmaxWRes, argmaxZero, wMask);
    }

    MicroAPI::RegTensor<T2> argmaxRes;
    MicroAPI::Muls(argmaxRes, argmaxDRes, hwInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxHRes, computeT2);
    MicroAPI::Muls(argmaxRes, argmaxRes, wInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxWRes, computeT2);

    // 最大值从未更新过对应索引修正为-1
    MicroAPI::Select(argmaxRes, argmaxRes, neg1Res, flagMask);

    MicroAPI::Adds(scatterIndexReg, scatterStartIdx, scatterOffset, computeU32);
    MicroAPI::DataCopyScatter(argmaxAddr, argmaxRes, scatterIndexReg, computeT2);
}

template <typename T>
__aicore__ inline void CalArgmaxIndex(
    MicroAPI::RegTensor<T>& argmaxReg, MicroAPI::RegTensor<int32_t>& dIndexReg, MicroAPI::RegTensor<int32_t>& hIndexReg,
    MicroAPI::RegTensor<int32_t>& wIndexReg, MicroAPI::RegTensor<T>& hwOutputConstReg,
    MicroAPI::RegTensor<T>& wOutputConstReg, int64_t curDIndex, int64_t curHIndex, int64_t curWIndex,
    int32_t cOutputAligned, MicroAPI::RegTensor<uint32_t>& outputRegIndex, int32_t hwOutputActual,
    int32_t wOutputActual)
{
    AscendC::MicroAPI::RegTensor<T> dTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> hTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> wTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg allMaskU32 =
        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Div(dTmpIndexReg, argmaxReg, hwOutputConstReg, allMask);
    if constexpr (std::is_same<T, int64_t>::value) {
        AscendC::MicroAPI::Adds(tmpReg, dTmpIndexReg, T(-curDIndex), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(dIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)dIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)dIndexReg);
    } else {
        AscendC::MicroAPI::Adds(dIndexReg, dTmpIndexReg, T(-curDIndex), allMask);
    }

    AscendC::MicroAPI::Mul(hTmpIndexReg, dTmpIndexReg, hwOutputConstReg, allMask);
    AscendC::MicroAPI::Sub(argmaxReg, argmaxReg, hTmpIndexReg, allMask);

    AscendC::MicroAPI::Div(hTmpIndexReg, argmaxReg, wOutputConstReg, allMask);
    if constexpr (std::is_same<T, int64_t>::value) {
        AscendC::MicroAPI::Adds(tmpReg, hTmpIndexReg, T(-curHIndex), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(hIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)hIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)hIndexReg);
    } else {
        AscendC::MicroAPI::Adds(hIndexReg, hTmpIndexReg, T(-curHIndex), allMask);
    }

    AscendC::MicroAPI::Mul(wTmpIndexReg, hTmpIndexReg, wOutputConstReg, allMask);
    AscendC::MicroAPI::Sub(wTmpIndexReg, argmaxReg, wTmpIndexReg, allMask);
    if constexpr (std::is_same<T, int64_t>::value) {
        AscendC::MicroAPI::Adds(tmpReg, wTmpIndexReg, T(-curWIndex), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(wIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)wIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)wIndexReg);
    } else {
        AscendC::MicroAPI::Adds(wIndexReg, wTmpIndexReg, T(-curWIndex), allMask);
    }

    AscendC::MicroAPI::Muls((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, dIndexReg, hwOutputActual, allMaskU32);
    AscendC::MicroAPI::Add(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, hIndexReg,
        allMaskU32);
    AscendC::MicroAPI::Muls(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
        wOutputActual, allMaskU32);
    AscendC::MicroAPI::Add(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, wIndexReg,
        allMaskU32);
    AscendC::MicroAPI::Muls(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
        cOutputAligned, allMaskU32);
    AscendC::MicroAPI::Add(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
        (AscendC::MicroAPI::RegTensor<int32_t>&)outputRegIndex, allMaskU32);
}

template <typename T1, typename T2, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3dGradScatterImpl(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& gradRegIndex, uint32_t argmaxMaskCount, MicroAPI::RegTensor<T2>& hwOutputConstReg,
    MicroAPI::RegTensor<T2>& wOutputConstReg, int64_t curDIndex, int64_t curHIndex, int64_t curWIndex,
    int32_t cOutputAligned, MicroAPI::RegTensor<uint32_t>& outputRegIndex, MicroAPI::RegTensor<int32_t>& zeroConstReg,
    MicroAPI::RegTensor<int32_t>& wMaxReg, MicroAPI::RegTensor<int32_t>& hMaxReg, MicroAPI::RegTensor<int32_t>& dMaxReg,
    int32_t hwOutputActual, int32_t wOutputActual)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<T2> argmaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = AscendC::MicroAPI::UpdateMask<T2>(maskT2);
    GetConCurrentInput<T1, T2, T2>(
        argmaxReg, gradReg, gradAddr, argmaxAddr, gradRegIndex, gradRegIndex, pregT1, pregT2);
    CalArgmaxIndex<T2>(
        argmaxReg, dIndexReg, hIndexReg, wIndexReg, hwOutputConstReg, wOutputConstReg, curDIndex, curHIndex, curWIndex,
        cOutputAligned, outputRegIndex, hwOutputActual, wOutputActual);
    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask3D(pregArgmax, dIndexReg, hIndexReg, wIndexReg, zeroConstReg, hMaxReg, dMaxReg, wMaxReg);
    }

    GradientAcc<T2>(yAddr, gradReg, argmaxReg, pregArgmax);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
class MaxPool3DGradNDHWCKernel {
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
    __aicore__ inline void ProcessNoArgmaxBlock();
    __aicore__ inline void ComputeArgmax();
    __aicore__ inline void ComputeOut();
    __aicore__ inline void ComputeSingleRow(
        __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void ComputeMultiRow(
        __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void ComputeMultiPlane(
        __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void SingleRowProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void SingleRowProcessVFInt64(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void MultiRowProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void MultiRowProcessVFInt64(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void MultiPlaneProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void MultiPlaneProcessVFInt64(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void CopyInMultiN();
    __aicore__ inline void CopyInSingleN();
    __aicore__ inline void CopyOutMultiN();
    __aicore__ inline void CopyOutSingleN();

    TPipe* pipe_;
    TQue<QuePosition::VECIN, QUE_BUFFER> inputQue_;
    TQue<QuePosition::VECIN, QUE_BUFFER> gradQue_;
    TQue<QuePosition::VECIN, QUE_BUFFER> argmaxQue_;
    TQue<QuePosition::VECOUT, QUE_BUFFER> outputQue_;
    TBuf<TPosition::VECCALC> helperTBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;

    const Pool3DGradNameSpace::Pool3DGradNDHWCTilingData* tilingData_;
    uint32_t blockIdx_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int64_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t VREG_LEN_T2 = V_REG_SIZE / sizeof(T2);
    constexpr static int64_t VREG_LEN_B32 = V_REG_SIZE / sizeof(uint32_t);

    int64_t nAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t nOutputActual_ = 1;
    int64_t dOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t cOutputActual_ = 1;

    int64_t cOutputActualAlign_ = 0;

    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t dGradActualStart_ = 0;
    int64_t hGradActualStart_ = 0;
    int64_t wGradActualStart_ = 0;

    int64_t dInputActual_ = 1;
    int64_t hInputActual_ = 1;
    int64_t wInputActual_ = 1;
    int64_t dInputActualPad_ = 1;
    int64_t hInputActualPad_ = 1;
    int64_t wInputActualPad_ = 1;

    int64_t gradGmOffset_ = 0;
    int64_t xGmOffset_ = 0;
    int64_t outputGmOffset_ = 0;

    int64_t baseBlockLeftOffsetInOcean_ = 0;
    int64_t baseBlockRightOffsetInOcean_ = 0;
    int64_t baseBlockTopOffsetInOcean_ = 0;
    int64_t baseBlockDownOffsetInOcean_ = 0;
    int64_t baseBlockFrontOffsetInOcean_ = 0;
    int64_t baseBlockBackOffsetInOcean_ = 0;

    int64_t xLocalUbOffset_ = 0;

    int64_t curDProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
};

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::Init(
    GM_ADDR x, GM_ADDR grad, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_->InitBuffer(inputQue_, QUE_BUFFER, tilingData_->inputBufferSize);
    pipe_->InitBuffer(gradQue_, QUE_BUFFER, tilingData_->gradBufferSize);
    pipe_->InitBuffer(argmaxQue_, QUE_BUFFER, tilingData_->argmaxBufferSize);
    pipe_->InitBuffer(outputQue_, QUE_BUFFER, tilingData_->outputBufferSize);
    pipe_->InitBuffer(helperTBuf_, HELPER_BUFFER_SIZE);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ScalarCompute(
    int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;
    int64_t dhwc =
        tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter;
    int64_t hwc = tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter;
    int64_t wc = tilingData_->wOutputOuter * tilingData_->cOutputOuter;

    nAxisIndex_ = baseBlockIdx / dhwc;
    baseBlockIdx = baseBlockIdx % dhwc;
    dAxisIndex_ = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    hAxisIndex_ = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    wAxisIndex_ = baseBlockIdx / tilingData_->cOutputOuter;
    cAxisIndex_ = baseBlockIdx % tilingData_->cOutputOuter;

    nOutputActual_ =
        nAxisIndex_ == (tilingData_->nOutputOuter - 1) ? tilingData_->nOutputTail : tilingData_->nOutputInner;
    dOutputActual_ =
        dAxisIndex_ == (tilingData_->dOutputOuter - 1) ? tilingData_->dOutputTail : tilingData_->dOutputInner;
    hOutputActual_ =
        hAxisIndex_ == (tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail : tilingData_->hOutputInner;
    wOutputActual_ =
        wAxisIndex_ == (tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail : tilingData_->wOutputInner;
    cOutputActual_ =
        cAxisIndex_ == (tilingData_->cOutputOuter - 1) ? tilingData_->cOutputTail : tilingData_->cOutputInner;

    cOutputActualAlign_ = ops::Aligned(cOutputActual_, int64_t(BLOCK_SIZE / sizeof(T1)));

    dGradActualStart_ = PStart(
        dAxisIndex_ * tilingData_->dOutputInner, tilingData_->padD, tilingData_->dKernel, 1, tilingData_->dStride);
    int64_t dGradActualEnd = PEnd(
        dAxisIndex_ * tilingData_->dOutputInner + dOutputActual_ - 1, tilingData_->padD, tilingData_->dStride,
        tilingData_->dGrad);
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
    dGradActual_ = dGradActualEnd - dGradActualStart_;
    wGradActual_ = wGradActualEnd - wGradActualStart_;
    hGradActual_ = hGradActualEnd - hGradActualStart_;

    curDProBatchSize_ = tilingData_->dProBatchSize > dGradActual_ ? dGradActual_ : tilingData_->dProBatchSize;
    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    int64_t cGradAxisOffset = cAxisIndex_ * tilingData_->cOutputInner;
    int64_t wGradAxisOffset = wGradActualStart_ * tilingData_->cOutput;
    int64_t hGradAxisOffset = hGradActualStart_ * tilingData_->wGrad * tilingData_->cOutput;
    int64_t dGradAxisOffset = dGradActualStart_ * tilingData_->hGrad * tilingData_->wGrad * tilingData_->cOutput;
    int64_t nGradAxisOffset = nAxisIndex_ * tilingData_->nOutputInner * tilingData_->dGrad * tilingData_->hGrad *
                              tilingData_->wGrad * tilingData_->cOutput;
    gradGmOffset_ = nGradAxisOffset + dGradAxisOffset + hGradAxisOffset + wGradAxisOffset + cGradAxisOffset;

    int64_t cOutputAxisOffset = cGradAxisOffset;
    int64_t wOutputAxisOffset = wAxisIndex_ * tilingData_->wOutputInner * tilingData_->cOutput;
    int64_t hOutputAxisOffset = hAxisIndex_ * tilingData_->hOutputInner * tilingData_->wOutput * tilingData_->cOutput;
    int64_t dOutputAxisOffset =
        dAxisIndex_ * tilingData_->dOutputInner * tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput;
    int64_t nOutputAxisOffset = nAxisIndex_ * tilingData_->nOutputInner * tilingData_->dOutput * tilingData_->hOutput *
                                tilingData_->wOutput * tilingData_->cOutput;

    outputGmOffset_ = nOutputAxisOffset + dOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset + cOutputAxisOffset;

    dInputActual_ = (dGradActual_ - 1) * tilingData_->dStride + tilingData_->dKernel;
    hInputActual_ = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    wInputActual_ = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;

    int64_t cInputAxisOffset = cGradAxisOffset;
    int64_t wInputAxisOffset = wGradAxisOffset * tilingData_->wStride;
    int64_t hInputAxisOffset = hGradAxisOffset * tilingData_->hStride;
    int64_t dInputAxisOffset = dGradAxisOffset * tilingData_->dStride;
    int64_t nInputAxisOffset = nOutputAxisOffset;

    dInputActualPad_ = dInputActual_;
    hInputActualPad_ = hInputActual_;
    wInputActualPad_ = wInputActual_;

    if constexpr (IS_PAD == 1) {
        int64_t frontOffset = dGradActualStart_ * tilingData_->dStride - tilingData_->padD;
        int64_t backOffset =
            dGradActualStart_ * tilingData_->dStride + dInputActualPad_ - tilingData_->dOutput - tilingData_->padD;
        int64_t topOffset = hGradActualStart_ * tilingData_->hStride - tilingData_->padH;
        int64_t downOffset =
            hGradActualStart_ * tilingData_->hStride + hInputActualPad_ - tilingData_->hOutput - tilingData_->padH;
        int64_t leftOffset = wGradActualStart_ * tilingData_->wStride - tilingData_->padW;
        int64_t rightOffset =
            wGradActualStart_ * tilingData_->wStride + wInputActualPad_ - tilingData_->wOutput - tilingData_->padW;

        // 计算输入在pad区域的数量
        baseBlockFrontOffsetInOcean_ = frontOffset >= 0 ? 0 : -frontOffset;
        baseBlockBackOffsetInOcean_ = backOffset >= 0 ? backOffset : 0;
        baseBlockTopOffsetInOcean_ = topOffset >= 0 ? 0 : -topOffset;
        baseBlockDownOffsetInOcean_ = downOffset >= 0 ? downOffset : 0;
        baseBlockLeftOffsetInOcean_ = leftOffset >= 0 ? 0 : -leftOffset;
        baseBlockRightOffsetInOcean_ = rightOffset >= 0 ? rightOffset : 0;
        // PAD时输入偏移
        xLocalUbOffset_ = baseBlockFrontOffsetInOcean_ * hInputActualPad_ * wInputActualPad_ * cOutputActualAlign_ +
                          baseBlockTopOffsetInOcean_ * wInputActualPad_ * cOutputActualAlign_ +
                          baseBlockLeftOffsetInOcean_ * cOutputActualAlign_;

        dInputActual_ = dInputActual_ - baseBlockFrontOffsetInOcean_ - baseBlockBackOffsetInOcean_;
        hInputActual_ = hInputActual_ - baseBlockTopOffsetInOcean_ - baseBlockDownOffsetInOcean_;
        wInputActual_ = wInputActual_ - baseBlockLeftOffsetInOcean_ - baseBlockRightOffsetInOcean_;

        dInputAxisOffset = baseBlockFrontOffsetInOcean_ == 0 ?
                               dInputAxisOffset - tilingData_->padD * tilingData_->hOutput * tilingData_->wOutput *
                                                      tilingData_->cOutput :
                               0;
        hInputAxisOffset = baseBlockTopOffsetInOcean_ == 0 ?
                               hInputAxisOffset - tilingData_->padH * tilingData_->wOutput * tilingData_->cOutput :
                               0;
        wInputAxisOffset =
            baseBlockLeftOffsetInOcean_ == 0 ? wInputAxisOffset - tilingData_->padW * tilingData_->cOutput : 0;
    }
    xGmOffset_ = nInputAxisOffset + dInputAxisOffset + hInputAxisOffset + wInputAxisOffset + cInputAxisOffset;
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, static_cast<T1>(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyIn()
{
    if constexpr (IS_SPLIT_N == 1) {
        CopyInMultiN();
    } else {
        CopyInSingleN();
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyOut()
{
    if constexpr (IS_SPLIT_N == 1) {
        CopyOutMultiN();
    } else {
        CopyOutSingleN();
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    int64_t curCoreProcessNum = (blockIdx_ + 1 == tilingData_->usedCoreNum) ? tilingData_->tailCoreProcessNum :
                                                                              tilingData_->normalCoreProcessNum;
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum; loopNum++) {
        ScalarCompute(loopNum);
        if (dGradActual_ <= 0 || hGradActual_ <= 0 || wGradActual_ <= 0) {
            ProcessNoArgmaxBlock();
            continue;
        }
        CopyIn();
        ComputeArgmax();
        ComputeOut();
        CopyOut();
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ComputeArgmax()
{
    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    LocalTensor<uint32_t> helpTensor = helperTBuf_.Get<uint32_t>();

    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    if constexpr (IS_PAD == 1) {
        FillPadNegVF(xAddr);
    }

    if (wGradActual_ * cOutputActual_ * DOUBLE > VREG_LEN_T2) {
        ComputeSingleRow(xAddr, argmaxAddr, helpAddr); // 拼w，并发wc
    } else if (hGradActual_ * wGradActual_ * cOutputActual_ > VREG_LEN_T2) {
        ComputeMultiRow(xAddr, argmaxAddr, helpAddr); // 拼hw，并发hwc
    } else {
        ComputeMultiPlane(xAddr, argmaxAddr, helpAddr); // 拼dhw，并发dhwc
    }

    inputQue_.FreeTensor(xLocal);
    argmaxQue_.EnQue(argmaxLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ComputeOut()
{
    uint32_t calCount = tilingData_->outputBufferSize / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();
    LocalTensor<uint32_t> helpTensor = helperTBuf_.Get<uint32_t>();

    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    uint32_t wConcurrentCount = wGradActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hGradActual_ / curHProBatchSize_;
    if constexpr (std::is_same<T2, int64_t>::value) {
        if (wConcurrentCount * cOutputActual_ * DOUBLE > VREG_LEN_T2) {
            SingleRowProcessVFInt64(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发wc
        } else if (hConcurrentCount * wConcurrentCount * cOutputActual_ * DOUBLE > VREG_LEN_T2) {
            MultiRowProcessVFInt64(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发hwc
        } else {
            MultiPlaneProcessVFInt64(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发dhwc
        }
    } else {
        if (wConcurrentCount * cOutputActual_ * DOUBLE > VREG_LEN_T2) {
            SingleRowProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发wc
        } else if (hConcurrentCount * wConcurrentCount * cOutputActual_ * DOUBLE > VREG_LEN_T2) {
            MultiRowProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发hwc
        } else {
            MultiPlaneProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr); // 并发dhwc
        }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
    argmaxQue_.FreeTensor(argmaxLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::FillPadNegVF(
    __local_mem__ T1* xLocalAddr)
{
    int32_t front = baseBlockFrontOffsetInOcean_;
    int32_t back = baseBlockBackOffsetInOcean_;
    int32_t top = baseBlockTopOffsetInOcean_;
    int32_t left = baseBlockLeftOffsetInOcean_;
    int32_t right = baseBlockRightOffsetInOcean_;
    int32_t down = baseBlockDownOffsetInOcean_;
    int64_t dInputActual = dInputActual_;
    int64_t hInputActual = hInputActual_;
    int64_t wInputActual = wInputActual_;
    int32_t cOutputActualAlign = cOutputActualAlign_;
    int32_t dInputActualAmend = (dGradActual_ - 1) * tilingData_->dStride + tilingData_->dKernel;
    int32_t hInputActualAmend = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    int32_t wInputActualAmend = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;
    uint32_t computeSize = V_REG_SIZE / sizeof(T1);

    int32_t hwPlaneSize = hInputActualAmend * wInputActualAmend * cOutputActualAlign;
    int32_t wPlaneSize = wInputActualAmend * cOutputActualAlign;

    uint32_t frontCount = front * hwPlaneSize;
    uint16_t frontRepeatTimes = (frontCount + computeSize - 1) / computeSize;

    uint32_t backCount = back * hwPlaneSize;
    uint16_t backRepeatTimes = (backCount + computeSize - 1) / computeSize;
    int32_t backStartOffset = (dInputActual + front) * hwPlaneSize;

    uint32_t topCount = top * wPlaneSize;
    uint16_t topRepeatTimes = (topCount + computeSize - 1) / computeSize;

    int32_t leftSingleRowCount = left * cOutputActualAlign;
    uint16_t leftSingleRowRepeatTimes = (leftSingleRowCount + computeSize - 1) / computeSize;
    int32_t leftStartOffset = topCount;

    int32_t rightSingleRowCount = right * cOutputActualAlign;
    uint16_t rightSingleRowRepeatTimes = (rightSingleRowCount + computeSize - 1) / computeSize;
    int32_t rightStartOffset = topCount + (wInputActual + left) * cOutputActualAlign;

    uint32_t downCount = down * wPlaneSize;
    uint16_t downRepeatTimes = (downCount + computeSize - 1) / computeSize;
    int32_t downStartOffset = (hInputActual + top) * wPlaneSize;

    uint16_t nOutputActual = nOutputActual_;
    int32_t nStartOffset = dInputActualAmend * hwPlaneSize;
    __VEC_SCOPE__

    {
        AscendC::MicroAPI::RegTensor<T1> negInfReg;
        SetNegInfReg(negInfReg);
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            // front
            uint32_t frontCountTmp = frontCount;
            for (uint16_t i = 0; i < frontRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(frontCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }

            for (uint16_t dIndex = 0; dIndex < static_cast<uint16_t>(dInputActual); dIndex++) {
                int32_t dOffset = nOffset + (dIndex + front) * hwPlaneSize;

                // top
                uint32_t topCountTmp = topCount;
                for (uint16_t i = 0; i < topRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(topCountTmp);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + dOffset + i * computeSize, negInfReg, preg);
                }

                // left
                for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                    int32_t leftOffset = hIndex * wPlaneSize + leftStartOffset;
                    uint32_t leftCount = leftSingleRowCount;
                    for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                        AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(leftCount);
                        AscendC::MicroAPI::DataCopy(
                            xLocalAddr + dOffset + leftOffset + i * computeSize, negInfReg, preg);
                    }
                }

                // right
                for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                    int32_t rightOffset = hIndex * wPlaneSize + rightStartOffset;
                    uint32_t rightCount = rightSingleRowCount;
                    for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                        AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(rightCount);
                        AscendC::MicroAPI::DataCopy(
                            xLocalAddr + dOffset + rightOffset + i * computeSize, negInfReg, preg);
                    }
                }

                // down
                uint32_t downCountTmp = downCount;
                for (uint16_t i = 0; i < downRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(downCountTmp);
                    AscendC::MicroAPI::DataCopy(
                        xLocalAddr + dOffset + downStartOffset + i * computeSize, negInfReg, preg);
                }
            }

            // back
            uint32_t backCountTmp = backCount;
            for (uint16_t i = 0; i < backRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(backCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + backStartOffset + i * computeSize, negInfReg, preg);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyInMultiN()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    // copy in x
    DataCopyExtParams copyOutParamX = {
        static_cast<uint16_t>(nOutputActual_ * tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput),
        static_cast<uint32_t>(tilingData_->cOutput * sizeof(T1)), static_cast<uint32_t>(0), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPad(xLocal[xLocalUbOffset_], xGm_[xGmOffset_], copyOutParamX, paramsT1);

    // copy in GRAD
    DataCopyExtParams copyOutParamGrad = {
        static_cast<uint16_t>(nOutputActual_ * tilingData_->dGrad * tilingData_->hGrad * tilingData_->wGrad),
        static_cast<uint32_t>(tilingData_->cOutput * sizeof(T1)), static_cast<uint32_t>(0), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset_], copyOutParamGrad, paramsT1);

    inputQue_.EnQue(xLocal);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyInSingleN()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    // copy in x
    LoopModeParams loopParamsX;
    loopParamsX.loop2Size = dInputActual_;
    loopParamsX.loop2SrcStride = tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);
    loopParamsX.loop2DstStride = hInputActualPad_ * wInputActualPad_ * cOutputActualAlign_ * sizeof(T1);

    loopParamsX.loop1Size = hInputActual_;
    loopParamsX.loop1SrcStride = tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);
    loopParamsX.loop1DstStride = wInputActualPad_ * cOutputActualAlign_ * sizeof(T1);

    SetLoopModePara(loopParamsX, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = wInputActual_;
    copyExtParams.blockLen = cOutputActual_ * sizeof(T1);
    copyExtParams.srcStride = (tilingData_->cOutput - cOutputActual_) * sizeof(T1);
    copyExtParams.dstStride = 0;

    DataCopyPad(xLocal[xLocalUbOffset_], xGm_[xGmOffset_], copyExtParams, paramsT1);

    // copy in grad
    LoopModeParams loopParamsGrad;
    loopParamsGrad.loop2Size = dGradActual_;
    loopParamsGrad.loop2SrcStride = tilingData_->hGrad * tilingData_->wGrad * tilingData_->cOutput * sizeof(T1);
    loopParamsGrad.loop2DstStride = hGradActual_ * wGradActual_ * cOutputActualAlign_ * sizeof(T1);

    loopParamsGrad.loop1Size = hGradActual_;
    loopParamsGrad.loop1SrcStride = tilingData_->wGrad * tilingData_->cOutput * sizeof(T1);
    loopParamsGrad.loop1DstStride = wGradActual_ * cOutputActualAlign_ * sizeof(T1);

    SetLoopModePara(loopParamsGrad, DataCopyMVType::OUT_TO_UB);
    copyExtParams.blockCount = wGradActual_;
    copyExtParams.blockLen = cOutputActual_ * sizeof(T1);
    copyExtParams.srcStride = (tilingData_->cOutput - cOutputActual_) * sizeof(T1);
    copyExtParams.dstStride = 0;

    DataCopyPad(gradLocal, gradGm_[gradGmOffset_], copyExtParams, paramsT1);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyOutMultiN()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();

    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(nOutputActual_ * tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput),
        static_cast<uint32_t>(tilingData_->cOutput * sizeof(T1)), static_cast<uint32_t>(0), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPad(yGm_[outputGmOffset_], yLocal, copyOutParamY);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::CopyOutSingleN()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();

    LoopModeParams loopParamsY;
    loopParamsY.loop2Size = dOutputActual_;
    loopParamsY.loop2SrcStride = hOutputActual_ * wOutputActual_ * cOutputActualAlign_ * sizeof(T1);
    loopParamsY.loop2DstStride = tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);

    loopParamsY.loop1Size = hOutputActual_;
    loopParamsY.loop1SrcStride = wOutputActual_ * cOutputActualAlign_ * sizeof(T1);
    loopParamsY.loop1DstStride = tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);

    SetLoopModePara(loopParamsY, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(wOutputActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset_], yLocal, copyOutParamY);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ComputeSingleRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t dStride = static_cast<uint16_t>(tilingData_->dStride);
    uint16_t hStride = static_cast<uint16_t>(tilingData_->hStride);
    uint16_t wStride = static_cast<uint16_t>(tilingData_->wStride);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padW);
    int32_t hwInput = static_cast<int32_t>(tilingData_->hOutput * tilingData_->wOutput);
    int32_t wInput = static_cast<int32_t>(tilingData_->wOutput);
    uint16_t wOutputActual = static_cast<uint16_t>(wGradActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    uint16_t loopN = nOutputActual_;
    uint16_t loopD = dGradActual_;
    uint16_t loopH = hGradActual_;

    constexpr uint32_t repeatElm = VREG_LEN_T2;
    uint16_t wFactor = repeatElm / tilingData_->cOutput;
    wFactor = wFactor > wGradActual_ ? wGradActual_ : wFactor;
    uint16_t loopW = static_cast<uint16_t>(wGradActual_ / wFactor);
    uint16_t tailW = static_cast<uint16_t>(wGradActual_ - loopW * wFactor);

    int32_t dInputActualAmend = (dGradActual_ - 1) * tilingData_->dStride + tilingData_->dKernel;
    int32_t hInputActualAmend = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    int32_t wInputActualAmend = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;
    int32_t ubNumDHWC = dInputActualAmend * hInputActualAmend * wInputActualAmend * cOutputActualAlign_;

    int64_t dBlockArgmaxOffset = dGradActualStart_ * tilingData_->dStride;
    int64_t wBlockArgmaxOffset = wGradActualStart_ * tilingData_->wStride;
    int64_t hBlockArgmaxOffset = hGradActualStart_ * tilingData_->hStride;

    uint32_t oneLoopStrideD = static_cast<uint32_t>(
        tilingData_->dStride * hInputActualAmend * wInputActualAmend *
        cOutputActualAlign_); // 输入D方向每次循环的stride
    uint32_t oneLoopStrideH = static_cast<uint32_t>(
        tilingData_->hStride * wInputActualAmend * cOutputActualAlign_); // 输入H方向每次循环的stride
    uint32_t oneLoopStrideW =
        static_cast<uint32_t>(tilingData_->wStride * wFactor * cOutputActualAlign_); // 输入W方向每次循环stride
    uint32_t oneLoopElements = static_cast<uint32_t>(wFactor * tilingData_->cOutput); // 一次循环处理的输出元素
    uint32_t tailLoopElements = tailW * tilingData_->cOutput;

    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradActual_ * cOutputActualAlign_);
    uint32_t planeStrideInUb = static_cast<uint32_t>(hInputActualAmend * wInputActualAmend * cOutputActualAlign_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * cOutputActualAlign_);

    int32_t num1D = tilingData_->cOutput;
    int32_t rate2D = tilingData_->wStride * cOutputActualAlign_;
    int32_t argmaxNum1D = tilingData_->cOutput;
    T2 argmaxRate2D = tilingData_->wStride;
    int32_t scatterIdxNum1D = tilingData_->cOutput;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        CalGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate2D, num1D);
        CalGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);
        CalGatterIndex2D<T2>(argmaxWStart, argmaxRate2D, static_cast<T2>(argmaxNum1D), 0);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, scatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_TWO, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, maskAllU32);
    }

    for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
        int64_t nGatterBase = nIdex * ubNumDHWC;
        int64_t nScatterBase = nIdex * oneNOutScatterElements;

        for (uint16_t dIdx = 0; dIdx < loopD; dIdx++) {
            int32_t dOffset = dIdx * oneLoopStrideD;
            T2 argmaxDOffset = dIdx * dStride + dBlockArgmaxOffset;

            for (uint16_t i = 0; i < loopH; i++) {
                int32_t hOffset = dOffset + i * oneLoopStrideH;
                T2 argmaxHOffset = i * hStride + hBlockArgmaxOffset;

                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<uint32_t> gatterStartIdx;
                    MicroAPI::RegTensor<T2> argmaxDStart;
                    MicroAPI::RegTensor<T2> argmaxHStart;
                    MicroAPI::RegTensor<T2> argmaxWStart;
                    MicroAPI::RegTensor<uint32_t> scatterStartIdx;
                    MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

                    AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
                    AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + VREG_LEN_B32);
                    AscendC::MicroAPI::DataCopy(
                        (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + VREG_LEN_B32 * INDEX_TWO);
                    MicroAPI::Duplicate(argmaxHStart, 0);
                    MicroAPI::Duplicate(argmaxDStart, 0);

                    MicroAPI::Adds(gatterStartIdx, gatterStartIdx, nGatterBase, maskAllU32);
                    MicroAPI::Adds(scatterStartIdx, scatterStartIdx, nScatterBase, maskAllU32);

                    for (uint16_t j = 0; j < loopW; j++) {
                        int32_t wOffset = j * oneLoopStrideW;
                        T2 argmaxWOffset = j * wStride * wFactor + wBlockArgmaxOffset;
                        int32_t gatterIndexOffset = hOffset + wOffset;
                        int32_t scatterOffset =
                            (j * wFactor + i * wOutputActual + dIdx * hGradActual_ * wOutputActual) * alignedC;

                        MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                            xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                            gatterStartIdx, oneLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                            argmaxHOffset, argmaxWOffset, scatterStartIdx, scatterOffset, padD, padH, padW, hwInput,
                            wInput);
                    }

                    // tail w
                    int32_t wOffset = loopW * oneLoopStrideW;
                    T2 argmaxWOffset = loopW * wStride * wFactor + wBlockArgmaxOffset;
                    int32_t gatterIndexOffset = hOffset + wOffset;
                    int32_t scatterOffset =
                        (loopW * wFactor + i * wOutputActual + dIdx * hGradActual_ * wOutputActual) * alignedC;

                    MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                        xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                        gatterStartIdx, tailLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                        argmaxHOffset, argmaxWOffset, scatterStartIdx, scatterOffset, padD, padH, padW, hwInput,
                        wInput);
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ComputeMultiRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t dStride = static_cast<uint16_t>(tilingData_->dStride);
    uint16_t hStride = static_cast<uint16_t>(tilingData_->hStride);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padW);
    int32_t hwInput = static_cast<int32_t>(tilingData_->hOutput * tilingData_->wOutput);
    int32_t wInput = static_cast<int32_t>(tilingData_->wOutput);
    uint16_t wOutputActual = static_cast<uint16_t>(wGradActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(nOutputActual_);
    uint16_t loopD = static_cast<uint16_t>(dGradActual_);
    constexpr uint32_t repeatElm = VREG_LEN_T2;
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (wGradActual_ * tilingData_->cOutput));
    hFactor = hFactor > hGradActual_ ? hGradActual_ : hFactor;
    uint16_t loopH = static_cast<uint16_t>(hGradActual_ / hFactor);
    uint16_t tailH = static_cast<uint16_t>(hGradActual_ - loopH * hFactor);

    int32_t dInputActualAmend = (dGradActual_ - 1) * tilingData_->dStride + tilingData_->dKernel;
    int32_t hInputActualAmend = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    int32_t wInputActualAmend = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;
    int32_t ubNumDHWC = dInputActualAmend * hInputActualAmend * wInputActualAmend * cOutputActualAlign_;

    int64_t dBlockArgmaxOffset = dGradActualStart_ * tilingData_->dStride;
    int64_t wBlockArgmaxOffset = wGradActualStart_ * tilingData_->wStride;
    int64_t hBlockArgmaxOffset = hGradActualStart_ * tilingData_->hStride;

    uint32_t oneLoopStrideD =
        static_cast<uint32_t>(dStride * hInputActualAmend * wInputActualAmend * cOutputActualAlign_);
    uint32_t oneLoopStrideH =
        static_cast<uint32_t>(hFactor * tilingData_->hStride * wInputActualAmend * cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * wGradActual_ * tilingData_->cOutput);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * wGradActual_ * tilingData_->cOutput);
    uint32_t planeStrideInUb = static_cast<uint32_t>(hInputActualAmend * wInputActualAmend * cOutputActualAlign_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradActual_ * cOutputActualAlign_);

    int32_t num1D = tilingData_->cOutput;
    int32_t rate2D = tilingData_->wStride * cOutputActualAlign_;
    int32_t num2D = wGradActual_ * tilingData_->cOutput;
    int32_t rate3D = tilingData_->hStride * wInputActualAmend * cOutputActualAlign_;
    T2 argmaxNum1D = tilingData_->cOutput;
    T2 argMaxRate2D = tilingData_->wStride;
    T2 argMaxNum2D = wGradActual_ * tilingData_->cOutput;
    T2 argHRate3D = tilingData_->hStride;
    int32_t scatterIdxNum1D = tilingData_->cOutput;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        CalGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        CalGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        CalGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, scatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_TWO, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_THREE, (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, maskAllU32);
    }

    for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
        int64_t nGatterBase = nIdex * ubNumDHWC;
        int64_t nScatterBase = nIdex * oneNOutScatterElements;

        for (uint16_t dIdx = 0; dIdx < loopD; dIdx++) {
            int32_t dGatterOffset = dIdx * oneLoopStrideD;
            T2 argmaxDOffset = dIdx * dStride + dBlockArgmaxOffset;

            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<uint32_t> gatterStartIdx;
                MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
                MicroAPI::RegTensor<T2> argmaxDStart;
                MicroAPI::RegTensor<T2> argmaxHStart;
                MicroAPI::RegTensor<T2> argmaxWStart;
                MicroAPI::RegTensor<uint32_t> scatterStartIdx;
                MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
                MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

                AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
                AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + VREG_LEN_B32);
                AscendC::MicroAPI::DataCopy(
                    (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + VREG_LEN_B32 * INDEX_TWO);
                AscendC::MicroAPI::DataCopy(
                    (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, helpAddr + VREG_LEN_B32 * INDEX_THREE);
                MicroAPI::Duplicate(argmaxDStart, 0);

                // 校正N
                MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nGatterBase, maskAllU32);
                MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nScatterBase, maskAllU32);

                for (uint16_t j = 0; j < loopH; j++) {
                    int32_t gatterIndexOffset = dGatterOffset + j * oneLoopStrideH;
                    T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                    T2 argmaxWOffset = wBlockArgmaxOffset;
                    int32_t scatterOffset =
                        (j * hFactor * wOutputActual + dIdx * hGradActual_ * wOutputActual) * alignedC;

                    MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                        xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                        gatterNStartIdx, oneLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                        argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padD, padH, padW, hwInput,
                        wInput);
                }

                // tail H
                int32_t gatterIndexOffset = dGatterOffset + loopH * oneLoopStrideH;
                T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset =
                    (loopH * hFactor * wOutputActual + dIdx * hGradActual_ * wOutputActual) * alignedC;

                MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                    gatterNStartIdx, tailLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                    argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padD, padH, padW, hwInput, wInput);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::ComputeMultiPlane(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t dStride = static_cast<uint16_t>(tilingData_->dStride);
    uint16_t hStride = static_cast<uint16_t>(tilingData_->hStride);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padW);
    int32_t hwInput = static_cast<int32_t>(tilingData_->hOutput * tilingData_->wOutput);
    int32_t wInput = static_cast<int32_t>(tilingData_->wOutput);
    uint16_t wOutputActual = static_cast<uint16_t>(wGradActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(nOutputActual_);
    constexpr uint32_t repeatElm = VREG_LEN_T2;
    uint16_t dFactor = static_cast<uint16_t>(repeatElm / (hGradActual_ * wGradActual_ * tilingData_->cOutput));
    dFactor = dFactor > dGradActual_ ? dGradActual_ : dFactor;
    uint16_t loopD = static_cast<uint16_t>(dGradActual_ / dFactor);
    uint16_t tailD = static_cast<uint16_t>(dGradActual_ - loopD * dFactor);

    int32_t dInputActualAmend = (dGradActual_ - 1) * tilingData_->dStride + tilingData_->dKernel;
    int32_t hInputActualAmend = (hGradActual_ - 1) * tilingData_->hStride + tilingData_->hKernel;
    int32_t wInputActualAmend = (wGradActual_ - 1) * tilingData_->wStride + tilingData_->wKernel;
    int32_t ubNumDHWC = dInputActualAmend * hInputActualAmend * wInputActualAmend * cOutputActualAlign_;

    int64_t dBlockArgmaxOffset = dGradActualStart_ * tilingData_->dStride;
    int64_t wBlockArgmaxOffset = wGradActualStart_ * tilingData_->wStride;
    int64_t hBlockArgmaxOffset = hGradActualStart_ * tilingData_->hStride;

    uint32_t oneLoopStrideD = static_cast<uint32_t>(
        dFactor * tilingData_->dStride * hInputActualAmend * wInputActualAmend * cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(dFactor * hGradActual_ * wGradActual_ * tilingData_->cOutput);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailD * hGradActual_ * wGradActual_ * tilingData_->cOutput);
    uint32_t planeStrideInUb = static_cast<uint32_t>(hInputActualAmend * wInputActualAmend * cOutputActualAlign_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActualAmend * cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradActual_ * cOutputActualAlign_);

    int32_t num1D = tilingData_->cOutput;
    int32_t rate2D = tilingData_->wStride * cOutputActualAlign_;
    int32_t num2D = wGradActual_ * tilingData_->cOutput;
    int32_t rate3D = tilingData_->hStride * wInputActualAmend * cOutputActualAlign_;
    int32_t num3D = hGradActual_ * wGradActual_ * tilingData_->cOutput;
    int32_t rate4D = tilingData_->dStride * hInputActualAmend * wInputActualAmend * cOutputActualAlign_;
    T2 argmaxNum1D = tilingData_->cOutput;
    T2 argmaxRate2D = tilingData_->wStride;
    T2 argmaxNum2D = wGradActual_ * tilingData_->cOutput;
    T2 argmaxRate3D = tilingData_->hStride;
    T2 argmaxNum3D = hGradActual_ * wGradActual_ * tilingData_->cOutput;
    T2 argmaxRate4D = tilingData_->dStride;
    int32_t scatterIdxNum1D = tilingData_->cOutput;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxDStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        CalGatterIndex4D<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        CalGatterIndex4D<T2>(argmaxWStart, 0, argmaxNum3D, 0, argmaxNum2D, argmaxRate2D, argmaxNum1D, 0);
        CalGatterIndex3D<T2>(argmaxHStart, 0, argmaxNum3D, argmaxRate3D, argmaxNum2D, 0);
        CalGatterIndex2D<T2>(argmaxDStart, argmaxRate4D, argmaxNum3D, 0);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, scatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_TWO, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_THREE, (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + VREG_LEN_B32 * INDEX_FOUR, (MicroAPI::RegTensor<uint32_t>&)argmaxDStart, maskAllU32);
    }

    for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> gatterStartIdx;
            MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
            MicroAPI::RegTensor<T2> argmaxDStart;
            MicroAPI::RegTensor<T2> argmaxHStart;
            MicroAPI::RegTensor<T2> argmaxWStart;
            MicroAPI::RegTensor<uint32_t> scatterStartIdx;
            MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
            MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

            AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
            AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + VREG_LEN_B32);
            AscendC::MicroAPI::DataCopy(
                (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + VREG_LEN_B32 * INDEX_TWO);
            AscendC::MicroAPI::DataCopy(
                (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, helpAddr + VREG_LEN_B32 * INDEX_THREE);
            AscendC::MicroAPI::DataCopy(
                (MicroAPI::RegTensor<uint32_t>&)argmaxDStart, helpAddr + VREG_LEN_B32 * INDEX_FOUR);

            // 校正N
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * ubNumDHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t dLoopIdx = 0; dLoopIdx < loopD; dLoopIdx++) {
                int32_t gatterIndexOffset = dLoopIdx * oneLoopStrideD;
                T2 argmaxDOffset = dLoopIdx * dStride * dFactor + dBlockArgmaxOffset;
                T2 argmaxHOffset = hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = dLoopIdx * dFactor * hGradActual_ * wOutputActual * alignedC;

                MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                    gatterNStartIdx, oneLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                    argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padD, padH, padW, hwInput, wInput);
            }

            // tail D
            int32_t gatterIndexOffset = loopD * oneLoopStrideD;
            T2 argmaxDOffset = loopD * dStride * dFactor + dBlockArgmaxOffset;
            T2 argmaxHOffset = hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopD * dFactor * hGradActual_ * wOutputActual * alignedC;

            MaxPool3dWithArgMaxGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kD, kH, kW, rowStrideInUb, planeStrideInUb, alignedC, gatterIndexOffset,
                gatterNStartIdx, tailLoopElements, argmaxDStart, argmaxHStart, argmaxWStart, argmaxDOffset,
                argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, padD, padH, padW, hwInput, wInput);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::SingleRowProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;

    uint16_t wConcurrentCount = VREG_LEN_T2 / cOutputActual;

    uint16_t repeatimes = wFullBatchCount / wConcurrentCount;
    uint16_t wRemain = wGradActual - repeatimes * wConcurrentCount * wProBatchSize;
    uint16_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain - wRemainBatch * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;

    uint32_t mask0 = wConcurrentCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wRepeatIdx * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                    cOutputAligned +
                                dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                    // 尾段整batch  用不满mask
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset =
                            (wBatchIdx + repeatimes * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 gradOffset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                         repeatimes * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                            cOutputAligned +
                                        dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::SingleRowProcessVFInt64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;

    uint16_t wConcurrentCount = VREG_LEN_T2 / cOutputActual;

    uint16_t repeatimes = wFullBatchCount / wConcurrentCount;
    uint16_t wRemain = wGradActual - repeatimes * wConcurrentCount * wProBatchSize;
    uint16_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain - wRemainBatch * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;

    uint32_t mask0 = wConcurrentCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wRepeatIdx * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                    cOutputAligned +
                                dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
            }
        }
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                    // 尾段整batch  用不满mask
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset =
                            (wBatchIdx + repeatimes * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 gradOffset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                         repeatimes * wConcurrentCount * wProBatchSize + hIdx * wGradActual) *
                                            cOutputAligned +
                                        dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::MultiRowProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t hGradActual = hGradActual_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint32_t hFullBatchCount = hGradActual / hProBatchSize;

    uint16_t hConcurrentCount = VREG_LEN_T2 / (cOutputActual * wFullBatchCount);

    uint16_t repeatimes = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hGradActual - repeatimes * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatch = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatch * hProBatchSize;
    uint16_t wRemainTail = wGradActual - wFullBatchCount * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;
    int32_t num2D = wFullBatchCount * tilingData_->cOutput;
    int32_t rate3D = hProBatchSize * wGradActual_ * cOutputAligned;

    uint32_t mask0 = hConcurrentCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = hConcurrentCount * 1 * cOutputActual;
    uint32_t mask2 = hRemainBatch * wFullBatchCount * cOutputActual;
    uint32_t mask3 = hRemainBatch * 1 * cOutputActual;
    uint32_t mask4 = 1 * wFullBatchCount * cOutputActual;
    uint32_t mask5 = cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex3D<int32_t>(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                for (uint16_t hIdx = 0; hIdx < repeatimes; hIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset = (wBatchIdx + hProBatchIdx * wGradActual +
                                                   hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                                      cOutputAligned +
                                                  dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                 hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                    cOutputAligned +
                                dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
                // 完整hProBatch
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset = (wBatchIdx + hProBatchIdx * wGradActual +
                                         repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                            cOutputAligned +
                                        dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask3, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
                // hRemainTail
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual + hRemainBatch * hProBatchSize * wGradActual +
                             repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask4, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wGradActual + hRemainBatch * hProBatchSize * wGradActual +
                                               repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                                  cOutputAligned +
                                              dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask5, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::MultiRowProcessVFInt64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t hGradActual = hGradActual_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint32_t hFullBatchCount = hGradActual / hProBatchSize;

    uint16_t hConcurrentCount = VREG_LEN_T2 / (cOutputActual * wFullBatchCount);

    uint16_t repeatimes = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hGradActual - repeatimes * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatch = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatch * hProBatchSize;
    uint16_t wRemainTail = wGradActual - wFullBatchCount * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;
    int32_t num2D = wFullBatchCount * tilingData_->cOutput;
    int32_t rate3D = hProBatchSize * wGradActual_ * cOutputAligned;

    uint32_t mask0 = hConcurrentCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = hConcurrentCount * 1 * cOutputActual;
    uint32_t mask2 = hRemainBatch * wFullBatchCount * cOutputActual;
    uint32_t mask3 = hRemainBatch * 1 * cOutputActual;
    uint32_t mask4 = 1 * wFullBatchCount * cOutputActual;
    uint32_t mask5 = cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex3D<int32_t>(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                for (uint16_t hIdx = 0; hIdx < repeatimes; hIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset = (wBatchIdx + hProBatchIdx * wGradActual +
                                                   hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                                      cOutputAligned +
                                                  dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                 hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                    cOutputAligned +
                                dGradBase + nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
            }
        }
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                // 完整hProBatch
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset = (wBatchIdx + hProBatchIdx * wGradActual +
                                         repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                            cOutputAligned +
                                        dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask3, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
                uint32_t dGradBase = dIdx * hGradActual * wGradActual * cOutputAligned;
                // hRemainTail
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual + hRemainBatch * hProBatchSize * wGradActual +
                             repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                cOutputAligned +
                            dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask4, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wGradActual + hRemainBatch * hProBatchSize * wGradActual +
                                               repeatimes * wGradActual * hProBatchSize * hConcurrentCount) *
                                                  cOutputAligned +
                                              dGradBase + nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask5, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::MultiPlaneProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t hGradActual = hGradActual_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t dProBatchSize = static_cast<uint16_t>(curDProBatchSize_);
    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint32_t hFullBatchCount = hGradActual / hProBatchSize;
    uint32_t dFullBatchCount = dGradActual / dProBatchSize;

    uint16_t dConcurrentCount = VREG_LEN_T2 / (cOutputActual * wFullBatchCount * hFullBatchCount);

    uint16_t repeatimes = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dGradActual - repeatimes * dConcurrentCount * dProBatchSize;

    uint16_t dRemainBatch = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatch * dProBatchSize;
    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;
    uint16_t wRemainTail = wGradActual - wFullBatchCount * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;
    int32_t num2D = wFullBatchCount * tilingData_->cOutput;
    int32_t rate3D = hProBatchSize * wGradActual_ * cOutputAligned;
    int32_t num3D = hFullBatchCount * wGradActual_ * tilingData_->cOutput;
    int32_t rate4D = dProBatchSize * hGradActual * wGradActual_ * cOutputAligned;

    uint32_t mask0 = dConcurrentCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = dConcurrentCount * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask2 = dConcurrentCount * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask3 = dConcurrentCount * 1 * 1 * cOutputActual;
    uint32_t mask4 = dRemainBatch * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask5 = dRemainBatch * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask6 = dRemainBatch * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask7 = dRemainBatch * 1 * 1 * cOutputActual;
    uint32_t mask8 = 1 * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask9 = 1 * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask10 = 1 * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask11 = cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex4D<int32_t>(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < repeatimes; dIdx++) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + hProBatchIdx * wGradActual + dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点w
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
                // 尾段零散点h
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点wh
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount +
                                 (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask3, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
            }
            // 完整dProBatch
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual + dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask4, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点w
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask5, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
                // 尾段零散点h
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask6, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点wh
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount +
                             (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask7, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
            // dRemainTail
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask8, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点w
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask9, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
                // 尾段零散点h
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask10, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点wh
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount +
                             (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask11, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD, const uint32_t IS_CHECK_RANGE, const uint32_t IS_SPLIT_N>
__aicore__ inline void MaxPool3DGradNDHWCKernel<T1, T2, IS_PAD, IS_CHECK_RANGE, IS_SPLIT_N>::MultiPlaneProcessVFInt64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t hwOutput = hOutput * wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputActualAlign_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t hwOutputActual = hOutputActual * wOutputActual;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t hGradActual = hGradActual_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);

    uint16_t dProBatchSize = static_cast<uint16_t>(curDProBatchSize_);
    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint32_t hFullBatchCount = hGradActual / hProBatchSize;
    uint32_t dFullBatchCount = dGradActual / dProBatchSize;

    uint16_t dConcurrentCount = VREG_LEN_T2 / (cOutputActual * wFullBatchCount * hFullBatchCount);

    uint16_t repeatimes = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dGradActual - repeatimes * dConcurrentCount * dProBatchSize;

    uint16_t dRemainBatch = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatch * dProBatchSize;
    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;
    uint16_t wRemainTail = wGradActual - wFullBatchCount * wProBatchSize;

    int32_t num1D = cOutputActual;
    int32_t rate2D = wProBatchSize * cOutputAligned;
    int32_t num2D = wFullBatchCount * tilingData_->cOutput;
    int32_t rate3D = hProBatchSize * wGradActual_ * cOutputAligned;
    int32_t num3D = hFullBatchCount * wGradActual_ * tilingData_->cOutput;
    int32_t rate4D = dProBatchSize * hGradActual * wGradActual_ * cOutputAligned;

    uint32_t mask0 = dConcurrentCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = dConcurrentCount * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask2 = dConcurrentCount * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask3 = dConcurrentCount * 1 * 1 * cOutputActual;
    uint32_t mask4 = dRemainBatch * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask5 = dRemainBatch * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask6 = dRemainBatch * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask7 = dRemainBatch * 1 * 1 * cOutputActual;
    uint32_t mask8 = 1 * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask9 = 1 * hFullBatchCount * 1 * cOutputActual;
    uint32_t mask10 = 1 * 1 * wFullBatchCount * cOutputActual;
    uint32_t mask11 = cOutputActual;

    // 预计算索引寄存器到helpAddr
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        CalGatterIndex4D<int32_t>(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        CalGatterIndex2D<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)cRegIndex, 0, num1D);

        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + VREG_LEN_B32, cRegIndex, allMaskU32);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        uint32_t nOutputOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;

        // VF1: repeatimes → dProBatch → hProBatch (mask0 + mask1)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            for (uint16_t dIdx = 0; dIdx < repeatimes; dIdx++) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + hProBatchIdx * wGradActual + dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask0, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点w
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask1, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
            }
        }

        // VF2: repeatimes → hRemainTail (mask2 + mask3)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            // 尾段零散点h
            for (uint16_t dIdx = 0; dIdx < repeatimes; dIdx++) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask2, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }

                        // 尾段零散点wh
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t gradOffset =
                                (wBatchIdx + wProBatchSize * wFullBatchCount +
                                 (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                                 dProBatchIdx * hGradActual * wGradActual +
                                 dIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                    cOutputAligned +
                                nGradOffset;
                            AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, gradRegIndex, mask3, hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                                hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                        }
                    }
                }
            }
        }

        // VF3: dProBatch → hProBatch (mask4 + mask5)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            // 完整dProBatch
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual + dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask4, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点w
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask5, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }

        // VF4: dProBatch → hRemainTail (mask6 + mask7)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            // 尾段零散点h
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask6, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点wh
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount +
                             (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask7, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }

        // VF5: dRemainTail → hProBatch (mask8 + mask9)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            // dRemainTail
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + hProBatchIdx * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask8, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点w
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask9, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }

        // VF6: dRemainTail → hRemainTail (mask10 + mask11)
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T2> hwOutputConstReg;
            AscendC::MicroAPI::RegTensor<T2> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T2(hwOutput));
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T2(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> cRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> gradRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> outputRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            // 从helpAddr恢复索引寄存器
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(cRegIndex, helpAddr + VREG_LEN_B32);

            AscendC::MicroAPI::Adds(outputRegIndex, cRegIndex, nOutputOffset, allMaskU32);
            // 尾段零散点h
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; dProBatchIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask10, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }

                    // 尾段零散点wh
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t gradOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount +
                             (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradActual +
                             (dRemainBatch * dProBatchSize + dProBatchIdx) * hGradActual * wGradActual +
                             repeatimes * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(gradRegIndex, initialRegIndex, gradOffset, allMaskU32);
                        MaxPool3dGradScatterImpl<T1, T2, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, gradRegIndex, mask11, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex, cOutputAligned, outputRegIndex, zeroConstReg, wMaxReg,
                            hMaxReg, dMaxReg, hwOutputActual, wOutputActual);
                    }
                }
            }
        }
    }
}
} // namespace MaxPool3DGradNDHWCKernelNameSpace
#endif // MAX_POOL3D_GRAD_NDHWC_KERNEL_H_