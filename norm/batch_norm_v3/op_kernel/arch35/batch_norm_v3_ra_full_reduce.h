/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/* !
 * \file batch_norm_v3_ra_full_reduce.h
 * \brief
 */
#ifndef BATCH_NORM_V3_RA_FULL_REDUCE_REGBASE_H
#define BATCH_NORM_V3_RA_FULL_REDUCE_REGBASE_H

#include "batch_norm_v3_regbase_common.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace BatchNormV3Ops {
using namespace AscendC;

using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

/**
 * @brief VF body of BatchNormV3RAFullReduce::CastToFp32.
 */

/**
 * @brief VF body of BatchNormV3RAFullReduce::CalculateMeanRLessThan2.
 */

/**
 * @brief VF body of BatchNormV3RAFullReduce::CalculateMeanRMoreThan8.
 *        All offsets / loop counts / scales are precomputed by the wrapper.
 */

/**
 * @brief VF body of BatchNormV3RAFullReduce::CalculateVarRLessThan2.
 */

/**
 * @brief VF body of BatchNormV3RAFullReduce::CalculateVarRMoreThan8.
 *        All offsets / loop counts / scales are precomputed by the wrapper.
 */

/**
 * @brief VF body of BatchNormV3RAFullReduce::CalculateNormalizeVF.
 */
template <typename T, typename T_BETA>
__simd_vf__ inline void RaFullReduceCalculateNormalizeVFBody(__ubuf__ float* xInUb, __ubuf__ T* yInUb,
                                                             __ubuf__ T_BETA* betaInUb, __ubuf__ T_BETA* gammaInUb,
                                                             __ubuf__ float* batchMeanInUb,
                                                             __ubuf__ float* batchRstdInUb, uint16_t currentANum,
                                                             uint16_t rLoopCount, uint16_t aLoopCount, uint32_t rStride)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> mean;

    RegTensor<float> x2;
    RegTensor<float> y2;
    RegTensor<float> rsqrtVar;

    RegTensor<float> beta;
    RegTensor<float> gamma;

    MaskReg pregLoop;
    uint32_t sreg2 = currentANum;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg2);
        LoadTwoTensorForDtypeT(betaInUb, gammaInUb, beta, gamma, pregLoop, pregLoop, static_cast<uint32_t>(k * VL_F32),
                               static_cast<uint32_t>(k * VL_F32));
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        LoadAlign(mean, batchMeanInUb, arOff0);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        LoadAlign(rsqrtVar, batchRstdInUb, arOff1);
        for (uint16_t r = 0; r < rLoopCount; r++) {
            AscendC::Reg::AddrReg xAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_F32, r, rStride);
            AscendC::Reg::AddrReg yAddr = AscendC::Reg::CreateAddrReg<T>(k, VL_F32, r, rStride);
            AscendC::Reg::LoadAlign(x2, xInUb, xAddr);
            Sub(x2, x2, mean, pregLoop);
            Mul(y2, x2, rsqrtVar, pregLoop);
            Mul(y2, y2, beta, pregLoop);
            Add(y2, y2, gamma, pregLoop);
            if constexpr (IsSameType<T, half>::value) {
                RegTensor<half> yFp16;
                Cast<half, float, NormCommon::castTraitB322B16>(yFp16, y2, pregLoop);
                AscendC::Reg::StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)yInUb, yFp16, yAddr, pregLoop);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                RegTensor<bfloat16_t> xBf16;
                Cast<bfloat16_t, float, NormCommon::castTraitB322B16>(xBf16, y2, pregLoop);
                AscendC::Reg::StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)yInUb, xBf16,
                                                                               yAddr, pregLoop);
            } else {
                AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), y2, yAddr, pregLoop);
            }
        }
    }
}

} // namespace BatchNormV3Ops

namespace BatchNormV3Ops {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
template <typename T>
__simd_vf__ inline void RaFullReduceCalculateMeanRLessThan2Body(__ubuf__ float* xInUb,
                                                                __ubuf__ float* batchMeanInUbAddr, uint32_t rStride,
                                                                uint16_t rLoopCount, uint16_t aLoopCount,
                                                                int64_t currentA, float n)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> xld;
    RegTensor<float> xmuls;
    RegTensor<float> sum;

    MaskReg pregLoop;
    uint32_t sreg0 = currentA;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        Duplicate(sum, 0.0, pregLoop);
        for (uint16_t i = 0; i < rLoopCount; i++) {
            LoadAlign(xld, (xInUb + static_cast<uint32_t>(i * rStride + k * VL_F32)));
            Muls(xmuls, xld, n, pregLoop);
            Add(sum, sum, xmuls, pregLoop);
        }
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        StoreAlign(batchMeanInUbAddr, sum, arOff2, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void RaFullReduceCalculateMeanRMoreThan8Body(
    __ubuf__ float* xInUb, __ubuf__ T* yInUb, __ubuf__ float* batchMeanInUbAddr, uint16_t remainderLoopCount,
    uint16_t quotientLoopCount, uint32_t remainderOffset, uint32_t curAAlignLen, uint32_t baseLineOffset,
    uint16_t binaryAddInnerLoop, uint16_t binaryAddKLoop, uint16_t binaryAddLastLoop, float n, float nCorrection,
    uint32_t validNumInXUb, uint16_t remainderTailCount, uint32_t quotientTailOffset, uint32_t remainderTailOffset,
    uint32_t remainderTailOffset0, uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
    uint32_t remainderTailOffset3, uint32_t remainderTailOffset4, uint32_t remainderTailOffset5,
    uint32_t remainderTailOffset6, uint32_t remainderTailOffset7, uint16_t aLoopCount, int64_t currentA)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t ROW_TWO_OFFSET = 2;
    constexpr uint32_t ROW_THREE_OFFSET = 3;
    constexpr uint32_t ROW_FOUR_OFFSET = 4;
    constexpr uint32_t ROW_FIVE_OFFSET = 5;
    constexpr uint32_t ROW_SIX_OFFSET = 6;
    constexpr uint32_t ROW_SEVEN_OFFSET = 7;

    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> x3Reg;
    RegTensor<float> x4Reg;

    RegTensor<float> nextRowReg;
    RegTensor<float> remReg;
    RegTensor<float> remNextRowReg;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0, pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = currentA;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_F32;
        StoreAlign((xInUb + validNumInXUb + aLoopOffset), zero, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            TwoRowAddMeanWithTail(x1Reg, xInUb, pregLoop, quotOffset, remOffset, quotOffset + curAAlignLen,
                                  remOffset + curAAlignLen, remReg, nextRowReg, remNextRowReg, n);
            TwoRowAddMeanWithTail(x2Reg, xInUb, pregLoop, quotOffset + ROW_TWO_OFFSET * curAAlignLen,
                                  remOffset + ROW_TWO_OFFSET * curAAlignLen,
                                  quotOffset + ROW_THREE_OFFSET * curAAlignLen,
                                  remOffset + ROW_THREE_OFFSET * curAAlignLen, remReg, nextRowReg, remNextRowReg, n);
            Add(x1Reg, x1Reg, x2Reg, pregLoop);
            TwoRowAddMeanWithTail(x3Reg, xInUb, pregLoop, quotOffset + ROW_FOUR_OFFSET * curAAlignLen,
                                  remOffset + ROW_FOUR_OFFSET * curAAlignLen,
                                  quotOffset + ROW_FIVE_OFFSET * curAAlignLen,
                                  remOffset + ROW_FIVE_OFFSET * curAAlignLen, remReg, nextRowReg, remNextRowReg, n);
            TwoRowAddMeanWithTail(x4Reg, xInUb, pregLoop, quotOffset + ROW_SIX_OFFSET * curAAlignLen,
                                  remOffset + ROW_SIX_OFFSET * curAAlignLen,
                                  quotOffset + ROW_SEVEN_OFFSET * curAAlignLen,
                                  remOffset + ROW_SEVEN_OFFSET * curAAlignLen, remReg, nextRowReg, remNextRowReg, n);
            Add(x3Reg, x3Reg, x4Reg, pregLoop);
            Add(x1Reg, x1Reg, x3Reg, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_F32, i, curAAlignLen);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), x1Reg, binAddr, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            TwoRowAddMeanWithTail(x1Reg, xInUb, pregLoop, quotientTailOffset + aLoopOffset,
                                  remainderTailOffset0 + aLoopOffset, quotientTailOffset + curAAlignLen + aLoopOffset,
                                  remainderTailOffset1 + aLoopOffset, remReg, nextRowReg, remNextRowReg, n);
            TwoRowAddMeanWithTail(
                x2Reg, xInUb, pregLoop, quotientTailOffset + ROW_TWO_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset2 + aLoopOffset, quotientTailOffset + ROW_THREE_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset3 + aLoopOffset, remReg, nextRowReg, remNextRowReg, n);
            Add(x1Reg, x1Reg, x2Reg, pregLoop);
            TwoRowAddMeanWithTail(
                x3Reg, xInUb, pregLoop, quotientTailOffset + ROW_FOUR_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset4 + aLoopOffset, quotientTailOffset + ROW_FIVE_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset5 + aLoopOffset, remReg, nextRowReg, remNextRowReg, n);
            TwoRowAddMeanWithTail(
                x4Reg, xInUb, pregLoop, quotientTailOffset + ROW_SIX_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset6 + aLoopOffset, quotientTailOffset + ROW_SEVEN_OFFSET * curAAlignLen + aLoopOffset,
                remainderTailOffset7 + aLoopOffset, remReg, nextRowReg, remNextRowReg, n);
            Add(x3Reg, x3Reg, x4Reg, pregLoop);
            Add(x1Reg, x1Reg, x3Reg, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount - 1) * curAAlignLen + aLoopOffset)),
                x1Reg, pregLoop);
        }
        // 剩余的前半部分，一次for循环，处理8行
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            TwoRowAddMean(x1Reg, xInUb, pregLoop, baseOffset, baseOffset + curAAlignLen, nextRowReg, n);
            TwoRowAddMean(x2Reg, xInUb, pregLoop, baseOffset + ROW_TWO_OFFSET * curAAlignLen,
                          baseOffset + ROW_THREE_OFFSET * curAAlignLen, nextRowReg, n);
            Add(x1Reg, x1Reg, x2Reg, pregLoop);
            TwoRowAddMean(x3Reg, xInUb, pregLoop, baseOffset + ROW_FOUR_OFFSET * curAAlignLen,
                          baseOffset + ROW_FIVE_OFFSET * curAAlignLen, nextRowReg, n);
            TwoRowAddMean(x4Reg, xInUb, pregLoop, baseOffset + ROW_SIX_OFFSET * curAAlignLen,
                          baseOffset + ROW_SEVEN_OFFSET * curAAlignLen, nextRowReg, n);
            Add(x3Reg, x3Reg, x4Reg, pregLoop);
            Add(x1Reg, x1Reg, x3Reg, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount + i) * curAAlignLen + aLoopOffset)),
                x1Reg, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        BinaryAddVF((__ubuf__ float*)yInUb, curAAlignLen, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                    pregLoop, aLoopOffset, x1Reg, x2Reg, x3Reg, x4Reg, k, VL_F32);
        LoadAlign(x1Reg, ((__ubuf__ float*)yInUb + aLoopOffset));
        Muls(x1Reg, x1Reg, nCorrection, pregLoop);
        StoreAlign((batchMeanInUbAddr + aLoopOffset), x1Reg, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void RaFullReduceCalculateVarRLessThan2Body(__ubuf__ float* xInUb, __ubuf__ float* batchMeanInUbAddr,
                                                               __ubuf__ float* batchRstdOutUbAddr, uint32_t rStride,
                                                               uint16_t rLoopCount, uint16_t aLoopCount,
                                                               int64_t currentA, float n)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> xld;
    RegTensor<float> xsub;
    RegTensor<float> xpow;
    RegTensor<float> xmuls;
    RegTensor<float> sum;
    RegTensor<float> mean;

    MaskReg pregLoop;
    uint32_t sreg0 = currentA;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        Duplicate(sum, 0.0, pregLoop);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        LoadAlign(mean, batchMeanInUbAddr, arOff3);
        for (uint16_t i = 0; i < rLoopCount; i++) {
            LoadAlign(xld, (xInUb + static_cast<uint32_t>(i * rStride + k * VL_F32)));
            Sub(xsub, xld, mean, pregLoop);
            Mul(xpow, xsub, xsub, pregLoop);
            Muls(xmuls, xpow, n, pregLoop);
            Add(sum, sum, xmuls, pregLoop);
        }
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        StoreAlign(batchRstdOutUbAddr, sum, arOff4, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void RaFullReduceCalculateVarRMoreThan8Body(
    __ubuf__ float* xInUb, __ubuf__ T* yInUb, __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdOutUbAddr,
    uint16_t remainderLoopCount, uint16_t quotientLoopCount, uint32_t remainderOffset, uint32_t baseLineOffset,
    uint32_t aLength, uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop,
    uint32_t validNumInXUb, float n, float nCorrection, uint16_t remainderTailCount, uint32_t quotientTailOffset,
    uint32_t remainderTailOffset, uint32_t remainderTailOffset0, uint32_t remainderTailOffset1,
    uint32_t remainderTailOffset2, uint32_t remainderTailOffset3, uint32_t remainderTailOffset4,
    uint32_t remainderTailOffset5, uint32_t remainderTailOffset6, uint32_t remainderTailOffset7, uint16_t aLoopCount,
    int64_t currentA)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t ROW_TWO_OFFSET = 2;
    constexpr uint32_t ROW_THREE_OFFSET = 3;
    constexpr uint32_t ROW_FOUR_OFFSET = 4;
    constexpr uint32_t ROW_FIVE_OFFSET = 5;
    constexpr uint32_t ROW_SIX_OFFSET = 6;
    constexpr uint32_t ROW_SEVEN_OFFSET = 7;

    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<float> x4;

    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;
    RegTensor<float> mean;

    MaskReg pregLoop;
    uint32_t sreg0 = currentA;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_F32;
        LoadAlign(mean, (batchMeanInUbAddr + aLoopOffset));
        StoreAlign((xInUb + validNumInXUb + aLoopOffset), mean, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            TwoRowAddVarWithTail(x1, xInUb, pregLoop, quotOffset, remOffset, quotOffset + aLength, remOffset + aLength,
                                 mean, rem, nextRow, remNextRow, n);
            TwoRowAddVarWithTail(x2, xInUb, pregLoop, quotOffset + ROW_TWO_OFFSET * aLength,
                                 remOffset + ROW_TWO_OFFSET * aLength, quotOffset + ROW_THREE_OFFSET * aLength,
                                 remOffset + ROW_THREE_OFFSET * aLength, mean, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddVarWithTail(x3, xInUb, pregLoop, quotOffset + ROW_FOUR_OFFSET * aLength,
                                 remOffset + ROW_FOUR_OFFSET * aLength, quotOffset + ROW_FIVE_OFFSET * aLength,
                                 remOffset + ROW_FIVE_OFFSET * aLength, mean, rem, nextRow, remNextRow, n);
            TwoRowAddVarWithTail(x4, xInUb, pregLoop, quotOffset + ROW_SIX_OFFSET * aLength,
                                 remOffset + ROW_SIX_OFFSET * aLength, quotOffset + ROW_SEVEN_OFFSET * aLength,
                                 remOffset + ROW_SEVEN_OFFSET * aLength, mean, rem, nextRow, remNextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_F32, i, aLength);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), x1, binAddr, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            TwoRowAddVarWithTail(x1, xInUb, pregLoop, quotientTailOffset + aLoopOffset,
                                 remainderTailOffset0 + aLoopOffset, quotientTailOffset + aLength + aLoopOffset,
                                 remainderTailOffset1 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            TwoRowAddVarWithTail(x2, xInUb, pregLoop, quotientTailOffset + ROW_TWO_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset2 + aLoopOffset,
                                 quotientTailOffset + ROW_THREE_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset3 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddVarWithTail(x3, xInUb, pregLoop, quotientTailOffset + ROW_FOUR_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset4 + aLoopOffset,
                                 quotientTailOffset + ROW_FIVE_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset5 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            TwoRowAddVarWithTail(x4, xInUb, pregLoop, quotientTailOffset + ROW_SIX_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset6 + aLoopOffset,
                                 quotientTailOffset + ROW_SEVEN_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset7 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount - 1) * aLength + aLoopOffset)), x1,
                pregLoop);
        }
        // 剩余的前半部分，一次for循环，处理8行
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            TwoRowAddVar(x1, xInUb, pregLoop, baseOffset, baseOffset + aLength, mean, nextRow, n);
            TwoRowAddVar(x2, xInUb, pregLoop, baseOffset + ROW_TWO_OFFSET * aLength,
                         baseOffset + ROW_THREE_OFFSET * aLength, mean, nextRow, n);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddVar(x3, xInUb, pregLoop, baseOffset + ROW_FOUR_OFFSET * aLength,
                         baseOffset + ROW_FIVE_OFFSET * aLength, mean, nextRow, n);
            TwoRowAddVar(x4, xInUb, pregLoop, baseOffset + ROW_SIX_OFFSET * aLength,
                         baseOffset + ROW_SEVEN_OFFSET * aLength, mean, nextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount + i) * aLength + aLoopOffset)), x1,
                pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        BinaryAddVF((__ubuf__ float*)yInUb, aLength, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, pregLoop,
                    aLoopOffset, x1, x2, x3, x4, k, VL_F32);
        LoadAlign(x1, ((__ubuf__ float*)yInUb + aLoopOffset));
        Muls(x1, x1, nCorrection, pregLoop);
        StoreAlign((batchRstdOutUbAddr + aLoopOffset), x1, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void RaFullReduceCastToFp32Body(__ubuf__ T* xInUb, __ubuf__ float* castInUb, int64_t calculateNum,
                                                   uint16_t loopCount)
{
    constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> tmp;
    MaskReg pregLoop;
    uint32_t sreg0 = calculateNum;
    for (uint16_t k = 0; k < loopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadOneTensorForDtypeT(xInUb, tmp, pregLoop, static_cast<uint32_t>(k * VL_F32));
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(k, VL_F32);
        StoreAlign(castInUb, tmp, arOff5, pregLoop);
    }
}

template <typename T, typename T_BETA, typename T_RUNNING_MEAN>
class BatchNormV3RAFullReduce {
public:
    __aicore__ inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
    {
        if (y > 0) {
            return (x + y - 1) / y;
        }
        return 0;
    }

    __aicore__ inline BatchNormV3RAFullReduce(const BatchNormV3RAFullReduceTilingData* tilingData)
    {
        this->r1 = tilingData->r1;
        this->a = tilingData->a;
        this->r1Quotient = tilingData->binaryAddQuotient;
        this->binaryAddK = tilingData->binaryAddK;
        this->binaryAddLast = tilingData->binaryAddLast;

        this->blockNum = tilingData->blockNum;
        this->aBlockFactor = tilingData->aBlockFactor;
        this->aFactor = tilingData->aFactor;
        this->powerOfTwoForR = tilingData->powerOfTwoForR;

        this->epsilon = tilingData->epsilon;
        this->momentum = tilingData->momentum;

        float one = 1.0;
        this->oneSubMomentum = one - this->momentum;

        this->besselCorrectionFactor = this->r1 == 1 ?
                                           AscendC::NumericLimits<float>::QuietNaN() :
                                           (static_cast<float>(this->r1) / static_cast<float>(this->r1 - 1));
        this->nFactor = static_cast<float>(1) / static_cast<float>(this->powerOfTwoForR);
        this->nCorrectionFactor = static_cast<float>(this->powerOfTwoForR) / static_cast<float>(this->r1);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR beta, GM_ADDR gamma, GM_ADDR mean, GM_ADDR var, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR var_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        auto blockIdx = GetBlockIdx();
        int64_t aGmOffset = this->aBlockFactor * blockIdx;

        this->singleA = (blockIdx == this->blockNum - 1) ? (this->a - this->aBlockFactor * (this->blockNum - 1)) :
                                                           this->aBlockFactor;
        xGm.SetGlobalBuffer((__gm__ T*)x + aGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T_BETA*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T_BETA*)gamma + aGmOffset);
        runningMeanGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)mean + aGmOffset);
        runningVarGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)var + aGmOffset);

        yGm.SetGlobalBuffer((__gm__ T*)y + aGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ float*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ float*)batch_rstd + aGmOffset);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)mean_out + aGmOffset);
        runningVarOutGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)var_out + aGmOffset);

        int64_t aFactorAlign = (((this->aFactor * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T);
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            pipe.InitBuffer(xQueue, DOUBLE_BUFFER, this->r1 * aFactorAlign * sizeof(T));
            pipe.InitBuffer(castBuf, (this->r1 + 1) * aFactorAlign * sizeof(float));
        } else {
            pipe.InitBuffer(xQueue, DOUBLE_BUFFER, (this->r1 + 1) * aFactorAlign * sizeof(T));
        }
        pipe.InitBuffer(yQueue, DOUBLE_BUFFER, this->r1 * aFactorAlign * sizeof(T));

        pipe.InitBuffer(betaQueue, DOUBLE_BUFFER, aFactorAlign * sizeof(T_BETA));
        pipe.InitBuffer(gammaQueue, DOUBLE_BUFFER, aFactorAlign * sizeof(T_BETA));

        int64_t aFactorAlignF32 = (((this->aFactor * FLOAT_BYTES + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                                  FLOAT_BYTES;
        pipe.InitBuffer(batchMeanQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe.InitBuffer(batchRstdQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));

        pipe.InitBuffer(runningMeanInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe.InitBuffer(runningVarInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe.InitBuffer(runningMeanOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe.InitBuffer(runningVarOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t quotient = (this->singleA + this->aFactor - 1) / this->aFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t aOffset = ubLoopIdx * this->aFactor;
            int64_t currentA = (ubLoopIdx == (quotient - 1)) ? (this->singleA - (quotient - 1) * this->aFactor) :
                                                               this->aFactor;
            currentANumAlign = (((currentA * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T);
            ProcessUB(aOffset, currentA);
        }
    }

private:
    __aicore__ inline void ProcessUB(int64_t aOffset, int64_t currentANum)
    {
        CopyInX(aOffset, currentANum);
        LocalTensor<T> xInUb = xQueue.template DeQue<T>();
        LocalTensor<T> yInUb = yQueue.AllocTensor<T>();
        LocalTensor<float> batchMeanOutUb = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchRstdOutUb = batchRstdQueue.AllocTensor<float>();
        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ float* xFp32InUbAddr = (__ubuf__ float*)xInUbAddr;

        __ubuf__ T* yInUbAddr = (__ubuf__ T*)yInUb.GetPhyAddr();
        __ubuf__ float* batchMeanOutUbAddr = (__ubuf__ float*)batchMeanOutUb.GetPhyAddr();
        __ubuf__ float* batchRstdOutUbAddr = (__ubuf__ float*)batchRstdOutUb.GetPhyAddr();

        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            LocalTensor<float> castInUb = castBuf.Get<float>();
            xFp32InUbAddr = (__ubuf__ float*)castInUb.GetPhyAddr();
            int64_t calculateNum = this->r1 * currentANumAlign;
            uint16_t loopCount = CEIL_DIV(calculateNum, VL_F32);
            asc_vf_call<RaFullReduceCastToFp32Body<T>>(xInUbAddr, xFp32InUbAddr, calculateNum, loopCount);
            CalculateMean(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, currentANum);
            CalculateVar(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, batchRstdOutUbAddr, currentANum);
        } else {
            CalculateMean(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, currentANum);
            CalculateVar(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, batchRstdOutUbAddr, currentANum);
        }
        CopyInGammaBetaCommon(betaQueue, gammaQueue, betaGm, gammaGm, aOffset, currentANum);
        CopyInRunningMeanVarCommon(runningMeanInQueue, runningVarInQueue, runningMeanGm, runningVarGm, aOffset,
                                   currentANum);

        LocalTensor<T_BETA> betaInUb = betaQueue.template DeQue<T_BETA>();
        LocalTensor<T_BETA> gammaInUb = gammaQueue.template DeQue<T_BETA>();
        LocalTensor<T_RUNNING_MEAN> runningMeanInUb = runningMeanInQueue.template DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> runningVarInUb = runningVarInQueue.template DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> runningMeanOutUb = runningMeanOutQueue.AllocTensor<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> runningVarOutUb = runningVarOutQueue.AllocTensor<T_RUNNING_MEAN>();
        __ubuf__ T_BETA* betaInUbAddr = (__ubuf__ T_BETA*)betaInUb.GetPhyAddr();
        __ubuf__ T_BETA* gammaInUbAddr = (__ubuf__ T_BETA*)gammaInUb.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* runningMeanInUbAddr = (__ubuf__ T_RUNNING_MEAN*)runningMeanInUb.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* runningVarInUbAddr = (__ubuf__ T_RUNNING_MEAN*)runningVarInUb.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* runningMeanOutUbAddr = (__ubuf__ T_RUNNING_MEAN*)runningMeanOutUb.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* runningVarOutUbAddr = (__ubuf__ T_RUNNING_MEAN*)runningVarOutUb.GetPhyAddr();

        uint16_t aLoop = CEIL_DIV(currentANum, VL_F32);
        CalculateRunningMeanVarWithRstdVF<T_RUNNING_MEAN>(batchMeanOutUbAddr, batchRstdOutUbAddr, runningMeanInUbAddr,
                                                          runningVarInUbAddr, runningMeanOutUbAddr, runningVarOutUbAddr,
                                                          currentANum, aLoop, VL_F32, this->besselCorrectionFactor,
                                                          this->momentum, this->oneSubMomentum, this->epsilon);
        QueueOperateAfterMeanVar(runningMeanInUb, runningVarInUb, batchMeanOutUb, batchRstdOutUb, runningMeanOutUb,
                                 runningVarOutUb);

        CopyOutRunningMeanVar(aOffset, currentANum);
        uint16_t normCurrentANum = static_cast<uint16_t>(currentANum);
        uint16_t rLoopCount = this->r1;
        uint16_t aLoopCount = CEIL_DIV(normCurrentANum, VL_F32);
        uint32_t rStride = currentANumAlign;
        asc_vf_call<RaFullReduceCalculateNormalizeVFBody<T, T_BETA>>(
            xFp32InUbAddr, yInUbAddr, betaInUbAddr, gammaInUbAddr, batchMeanOutUbAddr, batchRstdOutUbAddr,
            normCurrentANum, rLoopCount, aLoopCount, rStride);
        QueueOperateAfterNormalize(xInUb, betaInUb, gammaInUb, yInUb);
        CopyOutY(aOffset, currentANum);
        CopyOutBatchMeanRstdCommon(batchMeanQueue, batchRstdQueue, batchMeanGm, batchRstdGm, aOffset, currentANum);
    }

    __aicore__ inline void QueueOperateAfterMeanVar(LocalTensor<T_RUNNING_MEAN>& runningMeanInUb,
                                                    LocalTensor<T_RUNNING_MEAN>& runningVarInUb,
                                                    LocalTensor<float>& batchMeanOutUb,
                                                    LocalTensor<float>& batchRstdOutUb,
                                                    LocalTensor<T_RUNNING_MEAN>& runningMeanOutUb,
                                                    LocalTensor<T_RUNNING_MEAN>& runningVarOutUb)
    {
        runningMeanInQueue.FreeTensor(runningMeanInUb);
        runningVarInQueue.FreeTensor(runningVarInUb);
        batchMeanQueue.EnQue(batchMeanOutUb);
        batchRstdQueue.EnQue(batchRstdOutUb);
        runningMeanOutQueue.EnQue(runningMeanOutUb);
        runningVarOutQueue.EnQue(runningVarOutUb);
    }

    __aicore__ inline void QueueOperateAfterNormalize(LocalTensor<T>& xInUb, LocalTensor<T_BETA>& betaInUb,
                                                      LocalTensor<T_BETA>& gammaInUb, LocalTensor<T>& yInUb)
    {
        xQueue.FreeTensor(xInUb);
        betaQueue.FreeTensor(betaInUb);
        gammaQueue.FreeTensor(gammaInUb);
        yQueue.EnQue(yInUb);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue.AllocTensor<T>();
        if (currentANum * sizeof(T) <= NDDMA_THRESHOLD) {
            T constValue = 0;
            static constexpr NdDmaConfig config = {false};

            NdDmaLoopInfo<NDDMA_DIM_NUM> loopInfo;
            loopInfo.loopSize[0] = currentANum;
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopSrcStride[0] = 1;
            loopInfo.loopLpSize[0] = 0;
            loopInfo.loopRpSize[0] = 0;

            loopInfo.loopSize[1] = this->r1;
            loopInfo.loopDstStride[1] = currentANumAlign;
            loopInfo.loopSrcStride[1] = this->a;
            loopInfo.loopLpSize[1] = 0;
            loopInfo.loopRpSize[1] = 0;
            NdDmaParams<T, NDDMA_DIM_NUM> paramsMain = {loopInfo, constValue};
            DataCopy<T, NDDMA_DIM_NUM, config>(xInUb, xGm[offset], paramsMain);
        } else {
            DataCopyPadExtParams<T> dataCopyPadExtParams;
            dataCopyPadExtParams.leftPadding = 0;
            dataCopyPadExtParams.isPad = (currentANum != currentANumAlign);
            // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
            dataCopyPadExtParams.rightPadding = 0;
            dataCopyPadExtParams.paddingValue = 0;
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = this->r1;
            copyInParams.blockLen = currentANum * sizeof(T);
            copyInParams.srcStride = (this->a - currentANum) * sizeof(T);
            copyInParams.dstStride = 0;
            DataCopyPad(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
        }
        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> yOutUb = yQueue.template DeQue<T>();

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = this->r1;
        copyInParams.blockLen = currentANum * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->a - currentANum) * sizeof(T);
        DataCopyPad(yGm[offset], yOutUb, copyInParams);
        yQueue.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutRunningMeanVar(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T_RUNNING_MEAN> runningMeanOutUb = runningMeanOutQueue.template DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> runningVarOutUb = runningVarOutQueue.template DeQue<T_RUNNING_MEAN>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T_RUNNING_MEAN);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanOutGm[offset], runningMeanOutUb, copyInParams);
        DataCopyPad(runningVarOutGm[offset], runningVarOutUb, copyInParams);
        runningMeanOutQueue.FreeTensor(runningMeanOutUb);
        runningVarOutQueue.FreeTensor(runningVarOutUb);
    }

    __aicore__ inline void CalculateMean(__ubuf__ float* xInUb, __ubuf__ T* yInUb, __ubuf__ float* batchMeanInUbAddr,
                                         int64_t currentA)
    {
        if (this->r1 <= SCALE_COEF_TWO) {
            uint32_t rStride = (((currentA * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T);
            uint16_t rLoopCount = this->r1;
            float n = static_cast<float>(1) / static_cast<float>(this->r1);
            uint16_t aLoopCount = CEIL_DIV(currentA, VL_F32);
            asc_vf_call<RaFullReduceCalculateMeanRLessThan2Body<T>>(xInUb, batchMeanInUbAddr, rStride, rLoopCount,
                                                                    aLoopCount, currentA, n);
        } else if (this->r1 <= SCALE_COEF_FOUR) {
            CalculateRLessThanVF<false, SCALE_COEF_TWO>(xInUb, batchMeanInUbAddr, batchMeanInUbAddr, currentA,
                                                        currentANumAlign, this->r1, VL_F32, this->nFactor,
                                                        this->nCorrectionFactor);
        } else if (this->r1 <= SCALE_COEF_EIGHT) {
            CalculateRLessThanVF<false, SCALE_COEF_FOUR>(xInUb, batchMeanInUbAddr, batchMeanInUbAddr, currentA,
                                                         currentANumAlign, this->r1, VL_F32, this->nFactor,
                                                         this->nCorrectionFactor);
        } else {
            uint16_t remainderLoopCount = (this->r1 - this->r1Quotient + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT;
            uint16_t quotientLoopCount = (this->r1Quotient / SCALE_COEF_EIGHT) - remainderLoopCount;
            uint32_t remainderOffset = this->r1Quotient * currentANumAlign;

            uint32_t curAAlignLen = currentANumAlign;
            uint32_t baseLineOffset = SCALE_COEF_EIGHT * currentANumAlign;

            uint16_t binaryAddInnerLoop = this->r1Quotient / SCALE_COEF_EIGHT;
            uint16_t binaryAddKLoop = this->binaryAddK;
            uint16_t binaryAddLastLoop = this->binaryAddLast;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;
            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            uint16_t remainderTailCount = (this->r1 - this->r1Quotient) - (remainderLoopCount - 1) * SCALE_COEF_EIGHT;
            uint32_t quotientTailOffset = (remainderLoopCount - 1) * baseLineOffset;
            uint32_t remainderTailOffset = quotientTailOffset + remainderOffset;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderTailOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb :
                                                                             remainderTailOffset + curAAlignLen;
            uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_TWO_OFFSET * curAAlignLen;
            uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_THREE_OFFSET * curAAlignLen;
            uint32_t remainderTailOffset4 = (ROW_FOUR > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_FOUR_OFFSET * curAAlignLen;
            uint32_t remainderTailOffset5 = (ROW_FIVE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_FIVE_OFFSET * curAAlignLen;
            uint32_t remainderTailOffset6 = (ROW_SIX > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_SIX_OFFSET * curAAlignLen;
            uint32_t remainderTailOffset7 = (ROW_SEVEN > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_SEVEN_OFFSET * curAAlignLen;

            uint16_t aLoopCount = CEIL_DIV(currentA, VL_F32);
            asc_vf_call<RaFullReduceCalculateMeanRMoreThan8Body<T>>(
                xInUb, yInUb, batchMeanInUbAddr, remainderLoopCount, quotientLoopCount, remainderOffset, curAAlignLen,
                baseLineOffset, binaryAddInnerLoop, binaryAddKLoop, binaryAddLastLoop, n, nCorrection, validNumInXUb,
                remainderTailCount, quotientTailOffset, remainderTailOffset, remainderTailOffset0, remainderTailOffset1,
                remainderTailOffset2, remainderTailOffset3, remainderTailOffset4, remainderTailOffset5,
                remainderTailOffset6, remainderTailOffset7, aLoopCount, currentA);
        }
    }

    __aicore__ inline void CalculateVar(__ubuf__ float* xInUb, __ubuf__ T* yInUb, __ubuf__ float* batchMeanInUbAddr,
                                        __ubuf__ float* batchRstdInUbAddr, int64_t currentA)
    {
        if (this->r1 <= SCALE_COEF_TWO) {
            uint32_t rStride = (((currentA * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T);
            uint16_t rLoopCount = this->r1;
            float n = static_cast<float>(1) / static_cast<float>(this->r1);
            uint16_t aLoopCount = CEIL_DIV(currentA, VL_F32);
            asc_vf_call<RaFullReduceCalculateVarRLessThan2Body<T>>(xInUb, batchMeanInUbAddr, batchRstdInUbAddr, rStride,
                                                                   rLoopCount, aLoopCount, currentA, n);
        } else if (this->r1 <= SCALE_COEF_FOUR) {
            CalculateRLessThanVF<true, SCALE_COEF_TWO>(xInUb, batchMeanInUbAddr, batchRstdInUbAddr, currentA,
                                                       currentANumAlign, this->r1, VL_F32, this->nFactor,
                                                       this->nCorrectionFactor);
        } else if (this->r1 <= SCALE_COEF_EIGHT) {
            CalculateRLessThanVF<true, SCALE_COEF_FOUR>(xInUb, batchMeanInUbAddr, batchRstdInUbAddr, currentA,
                                                        currentANumAlign, this->r1, VL_F32, this->nFactor,
                                                        this->nCorrectionFactor);
        } else {
            uint16_t remainderLoopCount = (this->r1 - this->r1Quotient + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT;
            uint16_t quotientLoopCount = (this->r1Quotient / SCALE_COEF_EIGHT) - remainderLoopCount;
            uint32_t remainderOffset = this->r1Quotient * currentANumAlign;

            uint32_t baseLineOffset = SCALE_COEF_EIGHT * currentANumAlign;
            uint32_t aLength = currentANumAlign;

            uint16_t binaryAddKLoop = this->binaryAddK;
            uint16_t binaryAddInnerLoop = this->r1Quotient / SCALE_COEF_EIGHT;
            uint16_t binaryAddLastLoop = this->binaryAddLast;

            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;

            uint16_t remainderTailCount = (this->r1 - this->r1Quotient) - (remainderLoopCount - 1) * SCALE_COEF_EIGHT;
            uint32_t quotientTailOffset = (remainderLoopCount - 1) * baseLineOffset;
            uint32_t remainderTailOffset = quotientTailOffset + remainderOffset;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderTailOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb :
                                                                             remainderTailOffset + aLength;
            uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_TWO_OFFSET * aLength;
            uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_THREE_OFFSET * aLength;
            uint32_t remainderTailOffset4 = (ROW_FOUR > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_FOUR_OFFSET * aLength;
            uint32_t remainderTailOffset5 = (ROW_FIVE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_FIVE_OFFSET * aLength;
            uint32_t remainderTailOffset6 = (ROW_SIX > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_SIX_OFFSET * aLength;
            uint32_t remainderTailOffset7 = (ROW_SEVEN > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderTailOffset + ROW_SEVEN_OFFSET * aLength;

            uint16_t aLoopCount = CEIL_DIV(currentA, VL_F32);
            asc_vf_call<RaFullReduceCalculateVarRMoreThan8Body<T>>(
                xInUb, yInUb, batchMeanInUbAddr, batchRstdInUbAddr, remainderLoopCount, quotientLoopCount,
                remainderOffset, baseLineOffset, aLength, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                validNumInXUb, n, nCorrection, remainderTailCount, quotientTailOffset, remainderTailOffset,
                remainderTailOffset0, remainderTailOffset1, remainderTailOffset2, remainderTailOffset3,
                remainderTailOffset4, remainderTailOffset5, remainderTailOffset6, remainderTailOffset7, aLoopCount,
                currentA);
        }
    }

    /* global memory address */
    GlobalTensor<T> xGm;
    GlobalTensor<T_BETA> betaGm;
    GlobalTensor<T_BETA> gammaGm;
    GlobalTensor<T_RUNNING_MEAN> runningMeanGm;
    GlobalTensor<T_RUNNING_MEAN> runningVarGm;

    GlobalTensor<T> yGm;
    GlobalTensor<float> batchMeanGm;
    GlobalTensor<float> batchRstdGm;
    GlobalTensor<T_RUNNING_MEAN> runningMeanOutGm;
    GlobalTensor<T_RUNNING_MEAN> runningVarOutGm;

    /* variable */
    int64_t r1;
    int64_t powerOfTwoForR;
    int64_t aFactor;
    int64_t a;

    int64_t blockNum;
    int64_t aBlockFactor;
    int64_t singleA;
    int64_t currentANumAlign;

    int64_t r1Quotient;
    int64_t binaryAddK;
    int64_t binaryAddLast;

    static constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = 32;
    static constexpr uint32_t FLOAT_BYTES = 4;
    static constexpr int64_t DOUBLE_BUFFER = 2;
    static constexpr int64_t SCALE_COEF_TWO = 2;
    static constexpr int64_t SCALE_COEF_FOUR = 4;
    static constexpr int64_t SCALE_COEF_EIGHT = 8;
    static constexpr int64_t NDDMA_THRESHOLD = 32;
    static constexpr int64_t NDDMA_DIM_NUM = 2;

    static constexpr uint16_t ROW_ZERO = 0;
    static constexpr uint16_t ROW_ONE = 1;
    static constexpr uint16_t ROW_TWO = 2;
    static constexpr uint16_t ROW_THREE = 3;
    static constexpr uint16_t ROW_FOUR = 4;
    static constexpr uint16_t ROW_FIVE = 5;
    static constexpr uint16_t ROW_SIX = 6;
    static constexpr uint16_t ROW_SEVEN = 7;

    static constexpr uint32_t ROW_THREE_OFFSET = 3;
    static constexpr uint32_t ROW_TWO_OFFSET = 2;
    static constexpr uint32_t ROW_FOUR_OFFSET = 4;
    static constexpr uint32_t ROW_FIVE_OFFSET = 5;
    static constexpr uint32_t ROW_SIX_OFFSET = 6;
    static constexpr uint32_t ROW_SEVEN_OFFSET = 7;

    float epsilon = 1e-5;
    static constexpr float POS_INF = 3.40282366920938E+38;
    float momentum = 0.1;
    float besselCorrectionFactor;
    float oneSubMomentum;
    float nFactor;
    float nCorrectionFactor;

    /* ascendc variable */
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> xQueue;
    TQue<QuePosition::VECIN, 1> betaQueue;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TQue<QuePosition::VECIN, 1> runningMeanInQueue;
    TQue<QuePosition::VECIN, 1> runningVarInQueue;

    TQue<QuePosition::VECOUT, 1> yQueue;
    TQue<QuePosition::VECOUT, 1> batchMeanQueue;
    TQue<QuePosition::VECOUT, 1> batchRstdQueue;
    TQue<QuePosition::VECOUT, 1> runningMeanOutQueue;
    TQue<QuePosition::VECOUT, 1> runningVarOutQueue;

    TBuf<TPosition::VECCALC> castBuf;
};
} // namespace BatchNormV3Ops
#endif
