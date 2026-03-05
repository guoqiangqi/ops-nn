/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_grad_with_argmax_simd_impl.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_SIMD_IMPL_H_
#define MAX_POOL_GRAD_WITH_ARGMAX_SIMD_IMPL_H_

#include "max_pool3d_grad_with_argmax_simd.h"
namespace MaxPool3DGradWithArgmaxNCDHWNameSpace
{

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}
template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::Compute()
{
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);
    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();
    //UB
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;
    uint32_t dConcurrentCount = dArgmaxActual_ / curDProBatchSize_;

    // if (wConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
    //     AscendC::printf("W");
    // } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
    //     AscendC::printf("HW");
    // } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
    //    AscendC::printf("DHW");
    // } else {
    //     AscendC::printf("NC");
    // }
    LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
    if (wConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        multipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else {
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
    argmaxQue_.FreeTensor(argmaxLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::ProcessPerLoop()
{
    if (hArgmaxActual_ <= 0 || wArgmaxActual_ <= 0 || dArgmaxActual_ <= 0) {
        ProcessNoArgmaxBlock();
        return;
    }
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    const int64_t wOutput        = wOutput_;
    const int64_t wOutputActual  = wOutputActual_;
    const int64_t wOutputAligned = wOutputAligned_;
    const int64_t hOutputActual  = hOutputActual_;
    const int64_t dOutputActual  = dOutputActual_;

    const uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    const int64_t curDIndex = dAxisIndex_ * dOutputInner_;
    const int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    const int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    const uint16_t dArgmaxActual  = dArgmaxActual_;
    const int64_t  wArgmaxActual  = wArgmaxActual_;
    const int64_t  wArgmaxAligned = wArgmaxAligned_;
    const uint16_t hArgmaxActual  = hArgmaxActual_;

    const uint16_t wProBatchSize  = curWProBatchSize_;

    const uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual / wProBatchSize);
    const uint16_t computeSizeT2   = static_cast<uint16_t>(V_REG_SIZE / sizeof(T2));
    const uint16_t repeatimes      = static_cast<uint16_t>(wFullBatchCount / static_cast<uint32_t>(computeSizeT2));

    const uint32_t stepRepeat = static_cast<uint32_t>(computeSizeT2) * static_cast<uint32_t>(wProBatchSize);
    const uint32_t processed  = static_cast<uint32_t>(repeatimes) * stepRepeat;

    const uint32_t wRemain = static_cast<uint32_t>(wArgmaxActual) - processed;
    const uint32_t wRemainBatchCount = wRemain / static_cast<uint32_t>(wProBatchSize);
    const uint16_t wRemainTail = static_cast<uint16_t>(
        wRemain - wRemainBatchCount * static_cast<uint32_t>(wProBatchSize));

    const uint32_t one = 1;
    const uint32_t all = static_cast<uint32_t>(computeSizeT2);

    const T3 wOutScalar  = T3(wOutput);
    const T3 hwOutScalar = T3(hOutput_ * wOutput_);

    uint32_t magicHW, magicW;
    uint32_t shiftHW, shiftW;

    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, hwOutScalar);
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, wOutScalar);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
    }

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        const uint32_t highArgmaxOffset =
            static_cast<uint32_t>(highIdx) *
            static_cast<uint32_t>(dArgmaxActual) *
            static_cast<uint32_t>(hArgmaxActual) *
            static_cast<uint32_t>(wArgmaxAligned);

        const uint32_t highOutputOffset =
            static_cast<uint32_t>(highIdx) *
            static_cast<uint32_t>(dOutputActual) *
            static_cast<uint32_t>(hOutputActual) *
            static_cast<uint32_t>(wOutputAligned);

        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
            const uint32_t dArgmaxOffset =
                static_cast<uint32_t>(dIdx) *
                static_cast<uint32_t>(hArgmaxActual) *
                static_cast<uint32_t>(wArgmaxAligned);

            const uint32_t baseHD = highArgmaxOffset + dArgmaxOffset;

            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                const uint32_t baseH =
                    baseHD + static_cast<uint32_t>(hIdx) * static_cast<uint32_t>(wArgmaxAligned);

                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                    }

                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);

                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                    AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);

                    // -------- full repeats --------
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; ++wRepeatIdx) {
                        const uint32_t baseR = baseH + static_cast<uint32_t>(wRepeatIdx) * stepRepeat;
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            const uint32_t offset = baseR + static_cast<uint32_t>(wBatchIdx);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoSingleNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, all,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                wOutputAligned, highOutputOffset, hOutputActual,
                                zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
                        }
                    }

                    // -------- remain batches --------
                    const uint32_t baseRemain = baseH + processed;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        const uint32_t offset = baseRemain + static_cast<uint32_t>(wBatchIdx);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, wRemainBatchCount,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset, hOutputActual,
                            zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    // -------- tail --------
                    const uint32_t baseTail =
                        baseRemain + wRemainBatchCount * static_cast<uint32_t>(wProBatchSize);

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        const uint32_t offset = baseTail + static_cast<uint32_t>(wBatchIdx);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, one,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset, hOutputActual,
                            zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t hOutput = hOutput_;

    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;

    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t curDIndex = dAxisIndex_ * dOutputInner_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t dArgmaxActual = dArgmaxActual_;

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual / wProBatchSize);
    uint16_t wRemainTail = static_cast<uint16_t>(wArgmaxActual - static_cast<int64_t>(wFullBatchCount) * wProBatchSize);

    uint16_t hConcurrentCount = static_cast<uint16_t>(V_REG_SIZE / (wFullBatchCount * sizeof(T2)));

    uint16_t blockConcurrentCount = static_cast<uint16_t>(hFullBatchCount / hConcurrentCount);
    uint16_t hRemain = static_cast<uint16_t>(
        hArgmaxActual - static_cast<uint32_t>(blockConcurrentCount) * hConcurrentCount * hProBatchSize);

    uint16_t hRemainBatchCount = static_cast<uint16_t>(hRemain / hProBatchSize);
    uint16_t hRemainTail = static_cast<uint16_t>(hRemain - hRemainBatchCount * hProBatchSize);

    uint32_t blockOne = 1u * hConcurrentCount;
    uint32_t remainBatchOne = 1u * hRemainBatchCount;
    uint32_t remainTailOne = 1u;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    const T3 wOutScalar  = T3(wOutput);
    const T3 hwOutScalar = T3(hOutput_ * wOutput_);

    const int64_t wArgmaxAligned_i64 = wArgmaxAligned;
    const int64_t wArgmaxTailBase = static_cast<int64_t>(wProBatchSize) * static_cast<int64_t>(wFullBatchCount);

    const int64_t hIdxBlockStride = wArgmaxAligned_i64 *
                                   static_cast<int64_t>(hProBatchSize) *
                                   static_cast<int64_t>(hConcurrentCount);

    const int64_t remainBlockBase =
        static_cast<int64_t>(blockConcurrentCount) *
        static_cast<int64_t>(hConcurrentCount) *
        static_cast<int64_t>(hProBatchSize) *
        wArgmaxAligned_i64;

    const int64_t remainTailBase =
        static_cast<int64_t>(hRemainBatchCount) *
        static_cast<int64_t>(hProBatchSize) *
        wArgmaxAligned_i64;
    
    uint32_t magicHW, magicW, magicWFull;
    uint32_t shiftHW, shiftW, shiftWFull;

    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, hwOutScalar);
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, wOutScalar);
    GetUintDivMagicAndShift<uint32_t>(magicWFull, shiftWFull, wFullBatchCount);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                               wArgmaxAligned, wFullBatchCount, magicWFull, shiftWFull);
        DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxAligned);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
    }

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        const uint32_t highArgmaxOffset = static_cast<uint32_t>(
            static_cast<uint32_t>(highIdx) *
            static_cast<uint32_t>(dArgmaxActual) *
            static_cast<uint32_t>(hArgmaxActual) *
            static_cast<uint32_t>(wArgmaxAligned));

        const uint32_t highOutputOffset = static_cast<uint32_t>(
            static_cast<uint32_t>(highIdx) *
            static_cast<uint32_t>(dOutputActual) *
            static_cast<uint32_t>(hOutputActual) *
            static_cast<uint32_t>(wOutputAligned));

        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; dIdx++) {
            const uint32_t dArgmaxOffset = static_cast<uint32_t>(
                static_cast<uint32_t>(dIdx) *
                static_cast<uint32_t>(hArgmaxActual) *
                static_cast<uint32_t>(wArgmaxAligned));

            const uint32_t argmaxBaseDH = highArgmaxOffset + dArgmaxOffset;
            const uint32_t outputBaseH  = highOutputOffset;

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

                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);

                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                    const int64_t hIdxBase = static_cast<int64_t>(argmaxBaseDH) +
                                            static_cast<int64_t>(hIdx) * hIdxBlockStride;

                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        const int64_t hProBase = hIdxBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(hProBase + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskBlock,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, outputBaseH,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
                        }

                        const int64_t wTailBase = hProBase + wArgmaxTailBase;
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(wTailBase + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, blockOne,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, outputBaseH,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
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

                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);

                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                const int64_t remainBaseDH = static_cast<int64_t>(argmaxBaseDH) + remainBlockBase;

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    const int64_t hProBase = remainBaseDH + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hProBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskRemainBatch,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, outputBaseH,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTailBase = hProBase + wArgmaxTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTailBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, remainBatchOne,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, outputBaseH,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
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

                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);

                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                const int64_t remainTailBaseDH = static_cast<int64_t>(argmaxBaseDH) + remainBlockBase + remainTailBase;

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    const int64_t hProBase = remainTailBaseDH + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hProBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskRemainTail,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, outputBaseH,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTailBase = hProBase + wArgmaxTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTailBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, remainTailOne,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, outputBaseH,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::multipleLineDhwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t hOutput = hOutput_;
    int64_t dOutput = dOutput_;

    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;

    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t curDIndex = dAxisIndex_ * dOutputInner_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t dArgmaxActual = dArgmaxActual_;

    uint16_t dProBatchSize = curDProBatchSize_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint32_t hwFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t hwConcurrentCount = V_REG_SIZE / (hwFullBatchCount * sizeof(T2));

    uint16_t dFullBatchCount = dArgmaxActual / dProBatchSize;
    uint16_t dBlockConcurrentCount = dFullBatchCount / hwConcurrentCount;

    uint16_t dRemain = dArgmaxActual - dBlockConcurrentCount * hwConcurrentCount * dProBatchSize;

    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;

    uint16_t hRemainTail = hArgmaxActual - hFullBatchCount * hProBatchSize;

    uint32_t mask0 = hwConcurrentCount * hwFullBatchCount;
    uint32_t mask1 = hwConcurrentCount * hFullBatchCount * 1;
    uint32_t mask2 = hwConcurrentCount * 1 * wFullBatchCount;
    uint32_t mask3 = hwConcurrentCount * 1 * 1;

    uint32_t mask4 = dRemainBatchCount * hwFullBatchCount;
    uint32_t mask5 = dRemainBatchCount * hFullBatchCount * 1;
    uint32_t mask6 = dRemainBatchCount * 1 * wFullBatchCount;
    uint32_t mask7 = dRemainBatchCount * 1 * 1;

    uint32_t mask8 = hwFullBatchCount;
    uint32_t mask9 = hFullBatchCount;
    uint32_t mask10 = wFullBatchCount;
    uint32_t mask11 = 1;

    const int64_t wArgmaxAligned_i64 = wArgmaxAligned;
    const int64_t hArgmaxActual_i64  = static_cast<int64_t>(hArgmaxActual);

    const int64_t wTailBase = static_cast<int64_t>(wProBatchSize) * static_cast<int64_t>(wFullBatchCount);

    const int64_t dProStride = hArgmaxActual_i64 * wArgmaxAligned_i64;

    const int64_t dIdxStride =
        static_cast<int64_t>(dProBatchSize) * dProStride * static_cast<int64_t>(hwConcurrentCount);

    const int64_t hRemainBase = static_cast<int64_t>(hFullBatchCount) *
                                static_cast<int64_t>(hProBatchSize) *
                                wArgmaxAligned_i64;

    const int64_t dAfterBlockBase =
        static_cast<int64_t>(dBlockConcurrentCount) *
        static_cast<int64_t>(hwConcurrentCount) *
        static_cast<int64_t>(dProBatchSize) *
        dProStride;

    const int64_t dAfterRemainBase =
        (static_cast<int64_t>(dRemainBatchCount) + static_cast<int64_t>(dBlockConcurrentCount) * static_cast<int64_t>(hwConcurrentCount)) *
        static_cast<int64_t>(dProBatchSize) *
        dProStride;

    const T3 wOutScalar  = T3(wOutput);
    const T3 hwOutScalar = T3(wOutput * hOutput);

    uint32_t magicHW, magicW;
    uint32_t shiftHW, shiftW;

    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, hwOutScalar);
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, wOutScalar);

    uint32_t magicInitiaHW, magicInitiaH, magicInitiaW, magicInitia;
    uint32_t shiftInitiaHW, shiftInitiaH, shiftInitiaW, shiftInitia;
    GetUintDivMagicAndShift<uint32_t>(magicInitiaHW, shiftInitiaHW, hFullBatchCount * wFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaH, shiftInitiaH, hFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaW, shiftInitiaW, wFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitia, shiftInitia, 1);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, dProBatchSize, hProBatchSize, wProBatchSize,
                            hFullBatchCount, hArgmaxActual, wFullBatchCount, wArgmaxAligned,
                            magicInitiaHW, shiftInitiaHW, magicInitiaW, shiftInitiaW);
        Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, dProBatchSize, hProBatchSize, wArgmaxAligned,
                      hFullBatchCount, hArgmaxActual, magicInitiaH, shiftInitiaH);
        GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexDw, dProBatchSize, hProBatchSize, wProBatchSize,
                            1, hArgmaxActual, wFullBatchCount, wArgmaxAligned,
                            magicInitiaW, shiftInitiaW, magicInitiaW, shiftInitiaW);
        Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOneDw, dProBatchSize, hProBatchSize, wArgmaxAligned,
                      1, hArgmaxActual, magicInitia, shiftInitia);
        DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hProBatchSize,
                               wArgmaxAligned, wFullBatchCount, magicInitiaW, shiftInitiaW);
        DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hProBatchSize, wArgmaxAligned);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial3DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexDw, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOneDw, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndexOne, allMask);
    }

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;

        const int64_t highBase = static_cast<int64_t>(highArgmaxOffset);

        for (uint16_t dIdx = 0; dIdx < dBlockConcurrentCount; dIdx++) {
            const int64_t dIdxBase = highBase + static_cast<int64_t>(dIdx) * dIdxStride;

            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                const int64_t dProBase = dIdxBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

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
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        const int64_t hBase = dProBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, highOutputOffset,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
                        }

                        const int64_t wTail = hBase + wTailBase;
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, highOutputOffset,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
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
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexDw, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexOneDw, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                        const int64_t hBase =
                            dProBase + hRemainBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexDw, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, highOutputOffset,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
                        }

                        const int64_t wTail = hBase + wTailBase;
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOneDw, offset, allMaskU32);
                            DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3,
                                hwOutputConstReg, wOutputConstReg,
                                curDIndex, curHIndex, curWIndex,
                                hOutputActual, wOutputAligned, highOutputOffset,
                                zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                                magicHW, shiftHW, magicW, shiftW);
                        }
                    }
                }
            }
        }

        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            const int64_t dProBase = highBase + dAfterBlockBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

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
                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    const int64_t hBase = dProBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTail = hBase + wTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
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
                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial3DRegIndexDw, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                AscendC::MicroAPI::DataCopy(initial3DRegIndexOneDw, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    const int64_t hBase =
                        dProBase + hRemainBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexDw, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask6,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTail = hBase + wTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOneDw, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask7,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }
                }
            }
        }

        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; dProBatchIdx++) {
            const int64_t dProBase = highBase + dAfterRemainBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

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
                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));
                AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    const int64_t hBase = dProBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask8,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTail = hBase + wTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask9,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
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
                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);

                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));
                AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));

                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    const int64_t hBase =
                        dProBase + hRemainBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask10,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }

                    const int64_t wTail = hBase + wTailBase;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const T2 offset = static_cast<T2>(wTail + static_cast<int64_t>(wBatchIdx));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask11,
                            hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, dMaxReg,
                            magicHW, shiftHW, magicW, shiftW);
                    }
                }
            }
        }
    }
}


template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradWithArgmaxNCDHWKernel<T1, T2, T3, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int32_t highOutputPlaneActual = wOutputAligned * hOutputActual * dOutputActual;
    int64_t highAxisActual = highAxisActual_;
    int64_t curDIndex = dAxisIndex_ * dOutputInner_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t dArgmaxActual = dArgmaxActual_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t dProBatchSize = curDProBatchSize_;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint32_t dFullBatchCount = dArgmaxActual / dProBatchSize;
    uint16_t dRemainTail = dArgmaxActual % dProBatchSize;
    uint32_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t hRemainTail = hArgmaxActual % hProBatchSize;
    uint32_t dhwFullBatchCount = wFullBatchCount * hFullBatchCount * dFullBatchCount;
    uint16_t highConcurrentCount = V_REG_SIZE / (dhwFullBatchCount * sizeof(T2));
    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;
    int64_t depthStride = hArgmaxActual * wArgmaxAligned * dProBatchSize;
    int64_t highStride = dArgmaxActual * hArgmaxActual * wArgmaxAligned;

    uint32_t mask0 = highConcurrentCount * dFullBatchCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask1 = highConcurrentCount * dFullBatchCount * hFullBatchCount;
    uint32_t mask2 = highConcurrentCount * dFullBatchCount * wFullBatchCount;
    uint32_t mask3 = highConcurrentCount * dFullBatchCount;
    uint32_t mask4 = highConcurrentCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask5 = highConcurrentCount * hFullBatchCount;
    uint32_t mask6 = highConcurrentCount * wFullBatchCount;
    uint32_t mask7 = highConcurrentCount;

    uint32_t mask8  = highBlockRemainTail * dFullBatchCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask9  = highBlockRemainTail * dFullBatchCount * hFullBatchCount;
    uint32_t mask10 = highBlockRemainTail * dFullBatchCount * wFullBatchCount;
    uint32_t mask11 = highBlockRemainTail * dFullBatchCount;
    uint32_t mask12 = highBlockRemainTail * hFullBatchCount * wFullBatchCount;
    uint32_t mask13 = highBlockRemainTail * hFullBatchCount;
    uint32_t mask14 = highBlockRemainTail * wFullBatchCount;
    uint32_t mask15 = highBlockRemainTail;

    const int64_t wArgmaxAligned_i64 = wArgmaxAligned;
    const int64_t hArgmaxActual_i64  = static_cast<int64_t>(hArgmaxActual);
    const int64_t dArgmaxActual_i64  = static_cast<int64_t>(dArgmaxActual);

    const int64_t hStride1 = wArgmaxAligned_i64;
    const int64_t dProStride = hArgmaxActual_i64 * wArgmaxAligned_i64;

    const int64_t wTailBase = static_cast<int64_t>(wProBatchSize) * static_cast<int64_t>(wFullBatchCount);
    const int64_t hTailBase = static_cast<int64_t>(hProBatchSize) *
                              static_cast<int64_t>(hFullBatchCount) *
                              wArgmaxAligned_i64;
    const int64_t dTailBase = static_cast<int64_t>(dFullBatchCount) *
                              static_cast<int64_t>(dProBatchSize) *
                              dProStride;

    const int64_t highBlockStride = static_cast<int64_t>(highConcurrentCount) * highStride;
    const uint32_t cnt_dhw = dFullBatchCount * hFullBatchCount * wFullBatchCount;
    const uint32_t cnt_dh  = dFullBatchCount * hFullBatchCount;
    const uint32_t cnt_dw  = dFullBatchCount * wFullBatchCount;
    const uint32_t cnt_d   = dFullBatchCount;
    const uint32_t cnt_hw  = hFullBatchCount * wFullBatchCount;
    const uint32_t cnt_h   = hFullBatchCount;
    const uint32_t cnt_w   = wFullBatchCount;

    const T3 wOutScalar  = T3(wOutput);
    const T3 hwOutScalar = T3(wOutput_ * hOutput_);

    uint32_t magicHW, magicW;
    uint32_t shiftHW, shiftW;

    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, hwOutScalar);
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, wOutScalar);

    uint32_t magicInitiaDHW, magicInitiaHW, magicInitiaW, magicInitiaDH, magicInitiaH;
    uint32_t shiftInitiaDHW, shiftInitiaHW, shiftInitiaW, shiftInitiaDH, shiftInitiaH;
    GetUintDivMagicAndShift<uint32_t>(magicInitiaDHW, shiftInitiaDHW, dFullBatchCount * hFullBatchCount * wFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaHW, shiftInitiaHW, hFullBatchCount * wFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaW, shiftInitiaW, wFullBatchCount);

    GetUintDivMagicAndShift<uint32_t>(magicInitiaDH, shiftInitiaDH, dFullBatchCount * hFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaH, shiftInitiaH, hFullBatchCount);

    uint32_t magicInitiaDW, magicInitiaD, magicInitia;
    uint32_t shiftInitiaDW, shiftInitiaD, shiftInitia;
    GetUintDivMagicAndShift<uint32_t>(magicInitiaDW, shiftInitiaDW, dFullBatchCount * wFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitiaD, shiftInitiaD, dFullBatchCount);
    GetUintDivMagicAndShift<uint32_t>(magicInitia, shiftInitia, 1);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndex, wProBatchSize, hProBatchSize,
                            wArgmaxAligned, wFullBatchCount, hFullBatchCount, dFullBatchCount, depthStride, highStride,
                            magicInitiaDHW, shiftInitiaDHW, magicInitiaHW, shiftInitiaHW, magicInitiaW, shiftInitiaW);
        Gen4DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexOne, hProBatchSize, wArgmaxAligned,
                      hFullBatchCount, dFullBatchCount, depthStride, highStride,
                      magicInitiaDH, shiftInitiaDH, magicInitiaH, shiftInitiaH);
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexDW, wProBatchSize, hProBatchSize,
                            wArgmaxAligned, wFullBatchCount, 1, dFullBatchCount, depthStride, highStride,
                            magicInitiaDW, shiftInitiaDW, magicInitiaW, shiftInitiaW);
        Gen4DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexOneHD, hProBatchSize, wArgmaxAligned,
                      1, dFullBatchCount, depthStride, highStride,
                      magicInitiaD, shiftInitiaD, magicInitia, shiftInitia);
        GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, highStride, wProBatchSize, hProBatchSize,
                                wArgmaxAligned, wFullBatchCount, hFullBatchCount,
                                magicInitiaHW, shiftInitiaHW, magicInitiaW, shiftInitiaW);
        Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, highStride, hProBatchSize, wArgmaxAligned,
                          hFullBatchCount,
                          magicInitiaH, shiftInitiaH);
        GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, dArgmaxActual * hArgmaxActual,
                            wArgmaxAligned, wFullBatchCount,
                            magicInitiaW, shiftInitiaW);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, dArgmaxActual * hArgmaxActual, wArgmaxAligned);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial4DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexDW, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexOneHD, allMask);
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        const int64_t highBase = static_cast<int64_t>(highArgmaxOffset);

        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            const int64_t dBase = highBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                const int64_t hBase = dBase + static_cast<int64_t>(hProBatchIdx) * hStride1;

                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndex, helpAddr);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask0, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_dhw, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaDHW, shiftInitiaDHW);
                    }
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask1, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_dh, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaDH, shiftInitiaDH);
                    }
                }
            }
        }
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        const int64_t highBase = static_cast<int64_t>(highArgmaxOffset);

        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            const int64_t dBase = highBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

            for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
                const int64_t hBase = dBase + hTailBase + static_cast<int64_t>(hTailIdx) * wArgmaxAligned_i64;

                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexDW, helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexDW, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask2, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_dw, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaDW, shiftInitiaDW);
                    }
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexOneHD, helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOneHD, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask3, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_d, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaD, shiftInitiaD);
                    }
                }
            }
        }
    }
    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        const int64_t highBase = static_cast<int64_t>(highArgmaxOffset);

        for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
            const int64_t dBase = highBase + dTailBase + static_cast<int64_t>(dTailIdx) * dProStride;

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                const int64_t hBase = dBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask4, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_hw, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaHW, shiftInitiaHW);
                    }
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask5, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_h, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaH, shiftInitiaH);
                    }
                }
            }
        }
    }
    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        const int64_t highBase = static_cast<int64_t>(highArgmaxOffset);

        for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
            const int64_t dBase = highBase + dTailBase + static_cast<int64_t>(dTailIdx) * dProStride;

            for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
                const int64_t hBase = dBase + hTailBase + static_cast<int64_t>(hTailIdx) * wArgmaxAligned_i64;

                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask6, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, cnt_w, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitiaW, shiftInitiaW);
                    }
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                        AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                        AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                            mask7, hwOutputConstReg, wOutputConstReg,
                            curDIndex, curHIndex, curWIndex,
                            wOutputAligned, highOutputOffset,
                            hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                            highOutputPlaneActual, 1, helpAddr,
                            magicHW, shiftHW, magicW, shiftW,
                            magicInitia, shiftInitia);
                    }
                }
            }
        }
    }
    uint32_t highArgmaxOffset = highBlockConcurrentCount * highConcurrentCount * dArgmaxActual * hArgmaxActual * wArgmaxAligned;
    uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
    const int64_t highRemainBase = static_cast<int64_t>(highArgmaxOffset);

    for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
        const int64_t dBase = highRemainBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            const int64_t hBase = dBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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

                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndex, helpAddr);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask8, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_dhw, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaDHW, shiftInitiaDHW);
                }
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask9, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_dh, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaDH, shiftInitiaDH);
                }
            }
        }
    }

    for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
        const int64_t dBase = highRemainBase + static_cast<int64_t>(dProBatchIdx) * dProStride;

        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            const int64_t hBase = dBase + hTailBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexDW, helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexDW, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask10, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_dw, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaDW, shiftInitiaDW);
                }
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexOneHD, helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOneHD, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask11, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_d, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaD, shiftInitiaD);
                }
            }
        }
    }

    for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
        const int64_t dBase = highRemainBase + dTailBase + static_cast<int64_t>(dTailIdx) * dProStride;

        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            const int64_t hBase = dBase + static_cast<int64_t>(hProBatchIdx) * wArgmaxAligned_i64;

            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask12, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_hw, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaHW, shiftInitiaHW);
                }
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask13, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_h, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaH, shiftInitiaH);
                }
            }
        }
    }

    for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
        const int64_t dBase = highRemainBase + dTailBase + static_cast<int64_t>(dTailIdx) * dProStride;

        for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
            const int64_t hBase = dBase + hTailBase + static_cast<int64_t>(hTailIdx) * wArgmaxAligned_i64;

            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask14, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, cnt_w, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitiaW, shiftInitiaW);
                }
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset = static_cast<T2>(hBase + wTailBase + static_cast<int64_t>(wBatchIdx));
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
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, wOutScalar);
                    AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
                    AscendC::MicroAPI::Duplicate(hwOutputConstReg, hwOutScalar);
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));

                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                        mask15, hwOutputConstReg, wOutputConstReg,
                        curDIndex, curHIndex, curWIndex,
                        wOutputAligned, highOutputOffset,
                        hOutputActual, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, 1, helpAddr,
                        magicHW, shiftHW, magicW, shiftW,
                        magicInitia, shiftInitia);
                }
            }
        }
    }
}

}  // namespace MaxPool3DGradWithArgmaxNCDHWNameSpace
#endif  // MAX_POOL_GRAD_WITH_ARGMAX_SIMD_IMPL_H_



