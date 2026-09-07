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
 * \file max_pool3d_grad_ncdhw_impl_big_kernel.h
 * \brief NCDHW big-kernel forward: per-output-position window scan with argmax.
 *
 * Ported from the 2D production kernel (pool_grad_common/.../max_pool_grad_nchw_big_kernel.h)
 * extended to 3D: the D axis is looped outermost in the tile and participates in the
 * split ladder as the first split dimension (D -> H -> W).
 */

#ifndef MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H
#define MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H

#include "max_pool3d_grad_small_kernel.h"
#include "../../pool_3d_common/arch35/pool_big_kernel_utils.h"

namespace MaxPool3DSmallKernelNameSpace {

// ==================== ForwardBigKernel ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<TYPE_ARGMAX> argmaxLocal = argmaxBuff_.template Get<TYPE_ARGMAX>();
    Duplicate<TYPE_ARGMAX>(argmaxLocal, static_cast<TYPE_ARGMAX>(-1),
                           static_cast<uint32_t>(argmaxBufferSize_ / sizeof(TYPE_ARGMAX)));
    PipeBarrier<PIPE_ALL>();

    for (int64_t highIdx = 0; highIdx < highAxisActual_; highIdx++) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; wIdx++) {
                    int64_t curKD = 0;
                    int64_t curKH = 0;
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(highIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                        continue;
                    }
                    int64_t bufferOffset = highIdx * dArgmaxActual_ * hArgmaxActual_ * wArgmaxActual_ +
                                           dIdx * hArgmaxActual_ * wArgmaxActual_ + hIdx * wArgmaxActual_ + wIdx;
                    if (curKD * curKH * curKW <= maxCount_) {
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

// ==================== InitMergeBufferBigKernel ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::InitMergeBufferBigKernel()
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<float> maxValLocal = maxValBufBigKernel_.template Get<float>();
    Duplicate<float>(maxValLocal, AscendC::NumericLimits<float>::NegativeInfinity(),
                     static_cast<uint32_t>(MERGE_BUF_ALIGN / sizeof(float)));
    PipeBarrier<PIPE_ALL>();
}

// ==================== InitMergeBuffer ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::InitMergeBuffer(
    int64_t bufferOffset, int64_t initIndex)
{
    LocalTensor<TYPE_ARGMAX> argmaxLocal = argmaxBuff_.template Get<TYPE_ARGMAX>();
    __local_mem__ TYPE_ARGMAX* argmaxAddr = (__local_mem__ TYPE_ARGMAX*)argmaxLocal.GetPhyAddr();
    LocalTensor<float> maxValLocal = maxValBufBigKernel_.template Get<float>();
    __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> negInfVal;
        Reg::Duplicate(negInfVal, negInf);
        Reg::MaskReg pregOne = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
        PoolBigKernelUtils::StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);
        Reg::RegTensor<int32_t> initResIndex;
        Reg::Duplicate(initResIndex, static_cast<int32_t>(initIndex));
        PoolBigKernelUtils::StoreOneElement<int32_t, int32_t>(argmaxAddr, initResIndex, pregOne, bufferOffset);
    }
    PipeBarrier<PIPE_ALL>();
}

// ==================== CalcKernelSize ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t highIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    const int64_t ncOffset = highAxisIndex_ * highAxisInner_ + highIdx;
    const int64_t dOut = dArgmaxActualStart + dIdx;
    const int64_t hOut = hArgmaxActualStart + hIdx;
    const int64_t wOut = wArgmaxActualStart + wIdx;

    int64_t curOriginD = dOut * strideD_ - padD_;
    int64_t curOriginH = hOut * strideH_ - padH_;
    int64_t curOriginW = wOut * strideW_ - padW_;
    curKD = kernelD_;
    curKH = kernelH_;
    curKW = kernelW_;

    if (curOriginD < 0) {
        curKD += curOriginD;
        curOriginD = 0;
    }
    if (curOriginD + curKD > dOutput_) {
        curKD = dOutput_ - curOriginD;
    }
    if (curOriginH < 0) {
        curKH += curOriginH;
        curOriginH = 0;
    }
    if (curOriginH + curKH > hOutput_) {
        curKH = hOutput_ - curOriginH;
    }
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > wOutput_) {
        curKW = wOutput_ - curOriginW;
    }

    curOriginIndex = curOriginD * hOutput_ * wOutput_ + curOriginH * wOutput_ + curOriginW;
    curInOffset = ncOffset * dOutput_ * hOutput_ * wOutput_ + curOriginIndex;
}

// ==================== CopyInMultiRows_3D ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyInMultiRows_3D(
    int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD)
{
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.template AllocTensor<TYPE_ORIG_X>();
    DataCopyPadExtParams<TYPE_ORIG_X> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(blockCount);
    extParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(TYPE_ORIG_X));
    extParams.srcStride = static_cast<uint32_t>((wOutput_ - blockLen) * sizeof(TYPE_ORIG_X));
    extParams.dstStride = 0;
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = static_cast<uint32_t>(loopD);
    loopParams.loop1SrcStride = static_cast<uint32_t>(hOutput_ * wOutput_ * sizeof(TYPE_ORIG_X));
    loopParams.loop1DstStride = static_cast<uint32_t>(blockCount * blockLen * sizeof(TYPE_ORIG_X));
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad<TYPE_ORIG_X, AscendC::PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    PipeBarrier<PIPE_ALL>();
    inputQue_.template EnQue<TYPE_ORIG_X>(xLocal);
}

// ==================== NoSplitKernelProcess ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
{
    CopyInMultiRows_3D(curInOffset, curKW, curKH, curKD);
    ComputeSingleArgmax<false, false>(curKW * curKH * curKD, curKW, curOriginIndex, bufferOffset);
}

// ==================== SplitKernelProcess ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::SplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
{
    InitMergeBuffer(bufferOffset, curOriginIndex);
    if (curKW <= 0 || curKH <= 0 || curKD <= 0 || maxCount_ <= 0) {
        return;
    }
    const int64_t planeDhw = hOutput_ * wOutput_;
    if (curKH * curKW <= maxCount_) {
        const int64_t dFactor = maxCount_ / (curKH * curKW);
        const int64_t dLoops = (curKD + dFactor - 1) / dFactor;
        const int64_t dTail = curKD - (dLoops - 1) * dFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t dLoop = 0; dLoop < dLoops; ++dLoop) {
            const int64_t curdFactor = (dLoop == dLoops - 1) ? dTail : dFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curKH, curdFactor);
            ComputeSingleArgmax<true, false>(curKW * curKH * curdFactor, curKW, kernelOffset, bufferOffset);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curdFactor * planeDhw;
            kernelOffset += curdFactor * planeDhw;
        }
    } else if (curKW <= maxCount_) {
        const int64_t hFactor = maxCount_ / curKW;
        const int64_t hLoops = (curKH + hFactor - 1) / hFactor;
        const int64_t hTail = curKH - (hLoops - 1) * hFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
            const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curhFactor, 1);
            ComputeSingleArgmax<true, false>(curKW * curhFactor, curKW, kernelOffset, bufferOffset);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curhFactor * wOutput_;
            kernelOffset += curhFactor * wOutput_;
        }
    } else {
        const int64_t wFactor = maxCount_;
        const int64_t wLoops = (curKW + wFactor - 1) / wFactor;
        const int64_t wTail = curKW - (wLoops - 1) * wFactor;
        for (int64_t hLoop = 0; hLoop < curKH; ++hLoop) {
            int64_t inputOffset = curInOffset + hLoop * wOutput_;
            int64_t kernelOffset = curOriginIndex + hLoop * wOutput_;
            for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                const int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                CopyInSingleRow_3D(inputOffset, curFactor);
                ComputeSingleArgmax<true, true>(curFactor, curKW, kernelOffset, bufferOffset);
                PipeBarrier<PIPE_ALL>();
                inputOffset += curFactor;
                kernelOffset += curFactor;
            }
        }
    }
}

// ==================== CopyInSingleRow_3D ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyInSingleRow_3D(
    int64_t offset, int64_t blockLen)
{
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.template AllocTensor<TYPE_ORIG_X>();
    DataCopyPadExtParams<TYPE_ORIG_X> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(TYPE_ORIG_X));
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
    PipeBarrier<PIPE_ALL>();
    inputQue_.template EnQue<TYPE_ORIG_X>(xLocal);
}

// ==================== ComputeSingleArgmax ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
template <bool MERGE, bool SPLITKW>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ComputeSingleArgmax(
    int64_t dataCount, int64_t curKW, int64_t curOriginIndex, int64_t bufferOffset)
{
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.template DeQue<TYPE_ORIG_X>();
    __local_mem__ TYPE_ORIG_X* xLocalAddr = (__local_mem__ TYPE_ORIG_X*)xLocal.GetPhyAddr();
    LocalTensor<TYPE_ARGMAX> argmaxLocal = argmaxBuff_.template Get<TYPE_ARGMAX>();
    __local_mem__ TYPE_ARGMAX* argmaxAddr = (__local_mem__ TYPE_ARGMAX*)argmaxLocal.GetPhyAddr();
    LocalTensor<float> maxValLocal = maxValBufBigKernel_.template Get<float>();
    __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float);
    const uint16_t repeatTimes = static_cast<uint16_t>((dataCount + repeatElm - 1) / repeatElm);
    uint32_t num = repeatTimes * repeatElm;
    const uint32_t padNum = num - dataCount;
    constexpr int32_t padIndex = -1;
    __VEC_SCOPE__
    {
        PoolBigKernelUtils::DuplicateNegInf<TYPE_ORIG_X>(xLocalAddr, padNum, dataCount);
        Reg::RegTensor<float> res;
        Reg::RegTensor<int32_t> resIndex;
        Reg::RegTensor<int32_t> index;
        Reg::RegTensor<float> vd0;
        Reg::MaskReg nanMaskReg;
        Reg::MaskReg cmpMaskReg;
        Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::Duplicate(resIndex, padIndex);
        Reg::Duplicate(res, negInf);
        Reg::Arange(index, 0);
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            uint32_t maskNum = num;
            Reg::MaskReg p0 = Reg::UpdateMask<float>(maskNum);
            Reg::AddrReg offset = Reg::CreateAddrReg<TYPE_ORIG_X>(i, repeatElm);
            PoolBigKernelUtils::LoadOneTensor<TYPE_ORIG_X>(xLocalAddr, vd0, p0, offset);
            Reg::Compare<float, CMPMODE::NE>(nanMaskReg, vd0, vd0, maskAll);
            Reg::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
            Reg::MaskXor(cmpMaskReg, cmpMaskReg, nanMaskReg, maskAll);
            Reg::Select(res, vd0, res, cmpMaskReg);
            Reg::Select(resIndex, index, resIndex, cmpMaskReg);
            Reg::Adds(index, index, repeatElm, maskAll);
        }
        PoolBigKernelUtils::ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);
        Reg::MaskReg pregOne = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
        Reg::RegTensor<int32_t> realResIndex;
        PoolBigKernelUtils::CalcRealIndex<int32_t, SPLITKW>(realResIndex, index, curKW, wOutput_, curOriginIndex);
        if constexpr (MERGE) {
            Reg::RegTensor<int32_t> lastResIndex;
            PoolBigKernelUtils::LoadOneElement<int32_t, int32_t>(argmaxAddr, lastResIndex, pregOne, bufferOffset);
            Reg::RegTensor<float> lastRes;
            PoolBigKernelUtils::LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);
            Reg::MaskReg curNanMaskReg;
            Reg::MaskReg selReg;
            Reg::Compare<float, CMPMODE::NE>(curNanMaskReg, res, res, maskAll);
            Reg::Compare<float, CMPMODE::GT>(selReg, res, lastRes, maskAll);
            Reg::MaskXor(selReg, selReg, curNanMaskReg, maskAll);
            Reg::Select(res, res, lastRes, selReg);
            Reg::Select(realResIndex, realResIndex, lastResIndex, selReg);
            Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        }
        PoolBigKernelUtils::StoreOneElement<int32_t, int32_t>(argmaxAddr, realResIndex, pregOne, bufferOffset);
        if constexpr (MERGE) {
            PoolBigKernelUtils::StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
        }
    }
    PipeBarrier<PIPE_ALL>();
    inputQue_.template FreeTensor<TYPE_ORIG_X>(xLocal);
}

} // namespace MaxPool3DSmallKernelNameSpace

#endif // MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H
