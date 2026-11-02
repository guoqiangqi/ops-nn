/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file batch_norm_ra_full_reduce.h
 * \brief
 */
#ifndef NORM_BATCH_NORM_RA_FULL_REDUCE_H
#define NORM_BATCH_NORM_RA_FULL_REDUCE_H

#include "batch_norm_base.h"
#include "vf/batch_norm_vf_common.h"

namespace BatchNormOps {
using namespace AscendC;

// ---- 本文件私有的 __simd_callee__ 行合并 helper（仅被 VF 体内调用）。与 vf
// common 中的 同名函数签名不同（无 count 广播 / BinaryAddVF 参数顺序不同），以
// RaFullReduce 前缀区分。 ----

__simd_callee__ inline void RaFullReduceTwoRowAddForMeanWithTail(RegTensor<float>& dst, __ubuf__ float* input,
                                                                 MaskReg& preg, uint32_t offset1, uint32_t offset2,
                                                                 uint32_t offset3, uint32_t offset4,
                                                                 RegTensor<float>& rem, RegTensor<float>& nextRow,
                                                                 RegTensor<float>& remNextRow, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Muls(nextRow, nextRow, n, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void RaFullReduceTwoRowAddForMean(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                                         uint32_t offset1, uint32_t offset2, RegTensor<float>& nextRow,
                                                         float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Muls(dst, dst, n, preg);
    Muls(nextRow, nextRow, n, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void RaFullReduceTwoRowAddForVarWithTail(RegTensor<float>& dst, __ubuf__ float* input,
                                                                MaskReg& preg, uint32_t offset1, uint32_t offset2,
                                                                uint32_t offset3, uint32_t offset4,
                                                                RegTensor<float>& mean, RegTensor<float>& rem,
                                                                RegTensor<float>& nextRow, RegTensor<float>& remNextRow,
                                                                float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Sub(dst, dst, mean, preg);
    Sub(rem, rem, mean, preg);
    Mul(dst, dst, dst, preg);
    Mul(rem, rem, rem, preg);
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Sub(nextRow, nextRow, mean, preg);
    Sub(remNextRow, remNextRow, mean, preg);
    Mul(nextRow, nextRow, nextRow, preg);
    Mul(remNextRow, remNextRow, remNextRow, preg);
    Muls(nextRow, nextRow, n, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void RaFullReduceTwoRowAddForVar(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                                        uint32_t offset1, uint32_t offset2, RegTensor<float>& mean,
                                                        RegTensor<float>& nextRow, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Sub(dst, dst, mean, preg);
    Sub(nextRow, nextRow, mean, preg);
    Mul(dst, dst, dst, preg);
    Mul(nextRow, nextRow, nextRow, preg);
    Muls(dst, dst, n, preg);
    Muls(nextRow, nextRow, n, preg);
    Add(dst, dst, nextRow, preg);
}

// aIndex/aStride 由被 aIndex(外层 k)
// 循环包住的调用方传入（地址寄存器只能用循环索引变量， 每个 k 轮都从同一 base
// 重新起算，i 维 stride 取 0。
__simd_callee__ inline void RaFullReduceBinaryAdd(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride,
                                                  uint32_t offset, uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop,
                                                  uint16_t binaryAddLastLoop, MaskReg& pregLoop, RegTensor<float>& x1,
                                                  RegTensor<float>& x2, RegTensor<float>& x3, RegTensor<float>& x4,
                                                  uint16_t aIndex, uint32_t aStride)
{
    uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddInnerLoop = curBinaryAddInnerLoop / ROW_FOUR_OFFSET;
        for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
            LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET) * rLoopStride + offset)));
            LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + 1) * rLoopStride + offset)));
            Add(x1, x1, x2, pregLoop);
            LoadAlign(x3, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + ROW_TWO_OFFSET) * rLoopStride + offset)));
            LoadAlign(x4, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + ROW_THREE_OFFSET) * rLoopStride + offset)));
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AscendC::Reg::AddrReg wrAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, aStride, i, 0, j, rLoopStride);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)binaryAddTmpAddr), x1, wrAddr, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
        LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
        LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

/* !
 * \brief VF body of BatchNormRAFullReduce::CastToFp32：x 转换为 fp32 缓存。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateMeanRLessThan2：r1 <= 2
 * 逐行累加求 mean。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateMeanRLessThan4：r1 <= 4
 * 两行折叠求 mean。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateMeanRLessThan8：r1 <= 8
 * 四行折叠求 mean。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateMeanRMoreThan8：r1 > 8
 * 八行折叠 + 二分累加求 mean。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateVarRLessThan2：r1 <= 2
 * 逐行累加求 var。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateVarRLessThan4：r1 <= 4
 * 两行折叠求 var。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateVarRLessThan8：r1 <= 8
 * 四行折叠求 var。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateVarRMoreThan8：r1 > 8
 * 八行折叠 + 二分累加求 var。
 */

/* !
 * \brief VF body of BatchNormRAFullReduce::CalculateNormalizeVF：
 *        y = (x - mean) * rstd * beta + gamma（mean/rstd 按行加载）。
 */
template <typename T1, typename T2>
__simd_vf__ inline void RaFullReduceNormalizeVF(__ubuf__ float* xInUb, __ubuf__ T1* yInUb, __ubuf__ T2* betaInUb,
                                                __ubuf__ T2* gammaInUb, __ubuf__ float* batchMeanInUb,
                                                __ubuf__ float* batchRstdInUb, uint16_t rLoopCount, uint16_t aLoopCount,
                                                uint32_t rStride, uint16_t currentANum)
{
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
        LoadTwoTensorForDtypeT<T2>(beta, gamma, betaInUb, gammaInUb, pregLoop, pregLoop,
                                   static_cast<uint32_t>(k * VL_FP32), static_cast<uint32_t>(k * VL_FP32));
        AscendC::Reg::AddrReg meanRstdOff = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(mean, batchMeanInUb, meanRstdOff);
        LoadAlign(rsqrtVar, batchRstdInUb, meanRstdOff);
        for (uint16_t r = 0; r < rLoopCount; r++) {
            AscendC::Reg::AddrReg xAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32, r, rStride);
            AscendC::Reg::AddrReg yAddr = AscendC::Reg::CreateAddrReg<T1>(k, VL_FP32, r, rStride);
            AscendC::Reg::LoadAlign(x2, xInUb, xAddr);
            Sub(x2, x2, mean, pregLoop);
            Mul(y2, x2, rsqrtVar, pregLoop);
            Mul(y2, y2, beta, pregLoop);
            Add(y2, y2, gamma, pregLoop);
            if constexpr (IsSameType<T1, half>::value) {
                RegTensor<half> yFp16;
                Cast<half, float, castTraitB322B16>(yFp16, y2, pregLoop);
                AscendC::Reg::StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)yInUb, yFp16, yAddr, pregLoop);
            } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
                RegTensor<bfloat16_t> xBf16;
                Cast<bfloat16_t, float, castTraitB322B16>(xBf16, y2, pregLoop);
                AscendC::Reg::StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)yInUb, xBf16,
                                                                               yAddr, pregLoop);
            } else {
                AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), y2, yAddr, pregLoop);
            }
        }
    }
}

} // namespace BatchNormOps

namespace BatchNormOps {
using namespace AscendC;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
template <typename T1>
__simd_vf__ inline void RaFullReduceCastToFp32VF(__ubuf__ T1* xInUb, __ubuf__ float* castInUb, int64_t calculateNum,
                                                 uint16_t loopCount)
{
    RegTensor<float> tmp;
    MaskReg pregLoop;
    uint32_t sreg0 = calculateNum;
    for (uint16_t k = 0; k < loopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadTensorForDtypeT<T1>(tmp, xInUb, pregLoop, static_cast<uint32_t>(k * VL_FP32));
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        StoreAlign(castInUb, tmp, arOff2, pregLoop);
    }
}
template <typename T1>
__simd_vf__ inline void RaFullReduceMeanRMoreThan8VF(
    __ubuf__ float* xInUb, __ubuf__ T1* yInUb, __ubuf__ float* batchMeanInUbAddr, uint16_t remainderLoopCount,
    uint16_t quotientLoopCount, uint32_t remainderOffset, uint32_t baseLineOffset, uint32_t aLength,
    uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, uint32_t validNumInXUb, float n,
    float nCorrection, uint32_t quotientTailOffset, uint32_t remainderTailOffset, uint32_t remainderTailOffset0,
    uint32_t remainderTailOffset1, uint32_t remainderTailOffset2, uint32_t remainderTailOffset3,
    uint32_t remainderTailOffset4, uint32_t remainderTailOffset5, uint32_t remainderTailOffset6,
    uint32_t remainderTailOffset7, uint16_t aLoopCount, int64_t currentA)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<float> x4;

    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0, pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = currentA;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_FP32;
        StoreAlign((xInUb + validNumInXUb + aLoopOffset), zero, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            RaFullReduceTwoRowAddForMeanWithTail(x1, xInUb, pregLoop, quotOffset, remOffset, quotOffset + aLength,
                                                 remOffset + aLength, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForMeanWithTail(x2, xInUb, pregLoop, quotOffset + ROW_TWO_OFFSET * aLength,
                                                 remOffset + ROW_TWO_OFFSET * aLength,
                                                 quotOffset + ROW_THREE_OFFSET * aLength,
                                                 remOffset + ROW_THREE_OFFSET * aLength, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForMeanWithTail(x3, xInUb, pregLoop, quotOffset + ROW_FOUR_OFFSET * aLength,
                                                 remOffset + ROW_FOUR_OFFSET * aLength,
                                                 quotOffset + ROW_FIVE_OFFSET * aLength,
                                                 remOffset + ROW_FIVE_OFFSET * aLength, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForMeanWithTail(x4, xInUb, pregLoop, quotOffset + ROW_SIX_OFFSET * aLength,
                                                 remOffset + ROW_SIX_OFFSET * aLength,
                                                 quotOffset + ROW_SEVEN_OFFSET * aLength,
                                                 remOffset + ROW_SEVEN_OFFSET * aLength, rem, nextRow, remNextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32, i, aLength);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), x1, binAddr, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            RaFullReduceTwoRowAddForMeanWithTail(x1, xInUb, pregLoop, quotientTailOffset + aLoopOffset,
                                                 remainderTailOffset0 + aLoopOffset,
                                                 quotientTailOffset + aLength + aLoopOffset,
                                                 remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForMeanWithTail(
                x2, xInUb, pregLoop, quotientTailOffset + ROW_TWO_OFFSET * aLength + aLoopOffset,
                remainderTailOffset2 + aLoopOffset, quotientTailOffset + ROW_THREE_OFFSET * aLength + aLoopOffset,
                remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForMeanWithTail(
                x3, xInUb, pregLoop, quotientTailOffset + ROW_FOUR_OFFSET * aLength + aLoopOffset,
                remainderTailOffset4 + aLoopOffset, quotientTailOffset + ROW_FIVE_OFFSET * aLength + aLoopOffset,
                remainderTailOffset5 + aLoopOffset, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForMeanWithTail(
                x4, xInUb, pregLoop, quotientTailOffset + ROW_SIX_OFFSET * aLength + aLoopOffset,
                remainderTailOffset6 + aLoopOffset, quotientTailOffset + ROW_SEVEN_OFFSET * aLength + aLoopOffset,
                remainderTailOffset7 + aLoopOffset, rem, nextRow, remNextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount - 1) * aLength + aLoopOffset)), x1,
                pregLoop);
        }
        // 剩余的前半部分，一次for循环，处理8行
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            RaFullReduceTwoRowAddForMean(x1, xInUb, pregLoop, baseOffset, baseOffset + aLength, nextRow, n);
            RaFullReduceTwoRowAddForMean(x2, xInUb, pregLoop, baseOffset + ROW_TWO_OFFSET * aLength,
                                         baseOffset + ROW_THREE_OFFSET * aLength, nextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForMean(x3, xInUb, pregLoop, baseOffset + ROW_FOUR_OFFSET * aLength,
                                         baseOffset + ROW_FIVE_OFFSET * aLength, nextRow, n);
            RaFullReduceTwoRowAddForMean(x4, xInUb, pregLoop, baseOffset + ROW_SIX_OFFSET * aLength,
                                         baseOffset + ROW_SEVEN_OFFSET * aLength, nextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount + i) * aLength + aLoopOffset)), x1,
                pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RaFullReduceBinaryAdd((__ubuf__ float*)yInUb, aLength, aLoopOffset, binaryAddKLoop, binaryAddInnerLoop,
                              binaryAddLastLoop, pregLoop, x1, x2, x3, x4, k, VL_FP32);
        LoadAlign(x1, ((__ubuf__ float*)yInUb + aLoopOffset));
        Muls(x1, x1, nCorrection, pregLoop);
        StoreAlign((batchMeanInUbAddr + aLoopOffset), x1, pregLoop);
    }
}
template <typename T1>
__simd_vf__ inline void RaFullReduceVarRMoreThan8VF(
    __ubuf__ float* xInUb, __ubuf__ T1* yInUb, __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdOutUbAddr,
    uint16_t remainderLoopCount, uint16_t quotientLoopCount, uint32_t remainderOffset, uint32_t baseLineOffset,
    uint32_t aLength, uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop,
    uint32_t validNumInXUb, float n, float nCorrection, uint32_t quotientTailOffset, uint32_t remainderTailOffset,
    uint32_t remainderTailOffset0, uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
    uint32_t remainderTailOffset3, uint32_t remainderTailOffset4, uint32_t remainderTailOffset5,
    uint32_t remainderTailOffset6, uint32_t remainderTailOffset7, uint16_t aLoopCount, int64_t currentA)
{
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
        uint32_t aLoopOffset = k * VL_FP32;
        LoadAlign(mean, (batchMeanInUbAddr + aLoopOffset));
        StoreAlign((xInUb + validNumInXUb + aLoopOffset), mean, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            RaFullReduceTwoRowAddForVarWithTail(x1, xInUb, pregLoop, quotOffset, remOffset, quotOffset + aLength,
                                                remOffset + aLength, mean, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForVarWithTail(
                x2, xInUb, pregLoop, quotOffset + ROW_TWO_OFFSET * aLength, remOffset + ROW_TWO_OFFSET * aLength,
                quotOffset + ROW_THREE_OFFSET * aLength, remOffset + ROW_THREE_OFFSET * aLength, mean, rem, nextRow,
                remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForVarWithTail(
                x3, xInUb, pregLoop, quotOffset + ROW_FOUR_OFFSET * aLength, remOffset + ROW_FOUR_OFFSET * aLength,
                quotOffset + ROW_FIVE_OFFSET * aLength, remOffset + ROW_FIVE_OFFSET * aLength, mean, rem, nextRow,
                remNextRow, n);
            RaFullReduceTwoRowAddForVarWithTail(
                x4, xInUb, pregLoop, quotOffset + ROW_SIX_OFFSET * aLength, remOffset + ROW_SIX_OFFSET * aLength,
                quotOffset + ROW_SEVEN_OFFSET * aLength, remOffset + ROW_SEVEN_OFFSET * aLength, mean, rem, nextRow,
                remNextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32, i, aLength);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)yInUb), x1, binAddr, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            RaFullReduceTwoRowAddForVarWithTail(x1, xInUb, pregLoop, quotientTailOffset + aLoopOffset,
                                                remainderTailOffset0 + aLoopOffset,
                                                quotientTailOffset + aLength + aLoopOffset,
                                                remainderTailOffset1 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForVarWithTail(
                x2, xInUb, pregLoop, quotientTailOffset + ROW_TWO_OFFSET * aLength + aLoopOffset,
                remainderTailOffset2 + aLoopOffset, quotientTailOffset + ROW_THREE_OFFSET * aLength + aLoopOffset,
                remainderTailOffset3 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForVarWithTail(
                x3, xInUb, pregLoop, quotientTailOffset + ROW_FOUR_OFFSET * aLength + aLoopOffset,
                remainderTailOffset4 + aLoopOffset, quotientTailOffset + ROW_FIVE_OFFSET * aLength + aLoopOffset,
                remainderTailOffset5 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForVarWithTail(
                x4, xInUb, pregLoop, quotientTailOffset + ROW_SIX_OFFSET * aLength + aLoopOffset,
                remainderTailOffset6 + aLoopOffset, quotientTailOffset + ROW_SEVEN_OFFSET * aLength + aLoopOffset,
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
            RaFullReduceTwoRowAddForVar(x1, xInUb, pregLoop, baseOffset, baseOffset + aLength, mean, nextRow, n);
            RaFullReduceTwoRowAddForVar(x2, xInUb, pregLoop, baseOffset + ROW_TWO_OFFSET * aLength,
                                        baseOffset + ROW_THREE_OFFSET * aLength, mean, nextRow, n);
            Add(x1, x1, x2, pregLoop);
            RaFullReduceTwoRowAddForVar(x3, xInUb, pregLoop, baseOffset + ROW_FOUR_OFFSET * aLength,
                                        baseOffset + ROW_FIVE_OFFSET * aLength, mean, nextRow, n);
            RaFullReduceTwoRowAddForVar(x4, xInUb, pregLoop, baseOffset + ROW_SIX_OFFSET * aLength,
                                        baseOffset + ROW_SEVEN_OFFSET * aLength, mean, nextRow, n);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(
                ((__ubuf__ float*)yInUb + static_cast<uint32_t>((remainderLoopCount + i) * aLength + aLoopOffset)), x1,
                pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RaFullReduceBinaryAdd((__ubuf__ float*)yInUb, aLength, aLoopOffset, binaryAddKLoop, binaryAddInnerLoop,
                              binaryAddLastLoop, pregLoop, x1, x2, x3, x4, k, VL_FP32);
        LoadAlign(x1, ((__ubuf__ float*)yInUb + aLoopOffset));
        Muls(x1, x1, nCorrection, pregLoop);
        StoreAlign((batchRstdOutUbAddr + aLoopOffset), x1, pregLoop);
    }
}

template <typename T1, typename T2>
class BatchNormRAFullReduce {
public:
    __aicore__ inline BatchNormRAFullReduce(const BatchNormRAFullReduceTilingData* tilingData, TPipe* pipeIn)
    {
        this->pipe = pipeIn;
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

        this->useRunningMeanVar = tilingData->useRunningMeanVar > 0 ? true : false;

        if (this->useRunningMeanVar) {
            float one = 1.0;
            this->oneSubMomentum = one - this->momentum;
        }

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

        this->singleA = (blockIdx == this->blockNum - 1) ? (this->a - this->aBlockFactor * (this->blockNum - 1)) :
                                                           this->aBlockFactor;
        int64_t aGmOffset = this->aBlockFactor * blockIdx;
        xGm.SetGlobalBuffer((__gm__ T1*)x + aGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T2*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T2*)gamma + aGmOffset);
        if (this->useRunningMeanVar) {
            runningMeanGm.SetGlobalBuffer((__gm__ T2*)mean + aGmOffset);
            runningVarGm.SetGlobalBuffer((__gm__ T2*)var + aGmOffset);
        }

        yGm.SetGlobalBuffer((__gm__ T1*)y + aGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ float*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ float*)batch_rstd + aGmOffset);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T2*)mean_out + aGmOffset);
        runningVarOutGm.SetGlobalBuffer((__gm__ T2*)var_out + aGmOffset);

        int64_t aFactorAlign = (((this->aFactor * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T1);
        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            pipe->InitBuffer(xQueue, DOUBLE_BUFFER, this->r1 * aFactorAlign * sizeof(T1));
            pipe->InitBuffer(castBuf, (this->r1 + 1) * aFactorAlign * sizeof(float));
        } else {
            pipe->InitBuffer(xQueue, DOUBLE_BUFFER, (this->r1 + 1) * aFactorAlign * sizeof(T1));
        }
        pipe->InitBuffer(yQueue, DOUBLE_BUFFER, this->r1 * aFactorAlign * sizeof(T1));

        int64_t aFactorAlignF32 = (((this->aFactor * FLOAT_BYTES + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                                  FLOAT_BYTES;

        pipe->InitBuffer(betaQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(T2));
        pipe->InitBuffer(gammaQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(T2));

        pipe->InitBuffer(batchMeanQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe->InitBuffer(batchRstdQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));

        if (this->useRunningMeanVar) {
            pipe->InitBuffer(runningMeanInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
            pipe->InitBuffer(runningVarInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        }
        pipe->InitBuffer(runningMeanOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe->InitBuffer(runningVarOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t quotient = (this->singleA + this->aFactor - 1) / this->aFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t aOffset = ubLoopIdx * this->aFactor;
            int64_t currentA = (ubLoopIdx == (quotient - 1)) ? (this->singleA - (quotient - 1) * this->aFactor) :
                                                               this->aFactor;
            currentANumAlign = (((currentA * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T1);
            ProcessUB(aOffset, currentA);
        }
    }

private:
    __aicore__ inline void ProcessUB(int64_t aOffset, int64_t currentANum)
    {
        CopyInX(aOffset, currentANum);
        LocalTensor<T1> xInUb = xQueue.template DeQue<T1>();
        LocalTensor<T1> yInUb = yQueue.AllocTensor<T1>();
        LocalTensor<float> batchMeanOutUb = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchRstdOutUb = batchRstdQueue.AllocTensor<float>();
        __ubuf__ T1* xInUbAddr = (__ubuf__ T1*)xInUb.GetPhyAddr();
        __ubuf__ float* xFp32InUbAddr = (__ubuf__ float*)xInUbAddr;

        __ubuf__ T1* yInUbAddr = (__ubuf__ T1*)yInUb.GetPhyAddr();
        __ubuf__ float* batchMeanOutUbAddr = (__ubuf__ float*)batchMeanOutUb.GetPhyAddr();
        __ubuf__ float* batchRstdOutUbAddr = (__ubuf__ float*)batchRstdOutUb.GetPhyAddr();

        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            LocalTensor<float> castInUb = castBuf.Get<float>();
            xFp32InUbAddr = (__ubuf__ float*)castInUb.GetPhyAddr();
            int64_t calculateNum = this->r1 * currentANumAlign;
            uint16_t loopCount = ops::CeilDiv(calculateNum, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceCastToFp32VF<T1>>(xInUbAddr, xFp32InUbAddr, calculateNum, loopCount);
            CalculateMean(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, currentANum);
            CalculateVar(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, batchRstdOutUbAddr, currentANum);
        } else {
            CalculateMean(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, currentANum);
            CalculateVar(xFp32InUbAddr, yInUbAddr, batchMeanOutUbAddr, batchRstdOutUbAddr, currentANum);
        }
        CopyInGammaBeta(aOffset, currentANum);
        if (this->useRunningMeanVar) {
            CopyInRunningMeanVar(aOffset, currentANum);
        }

        LocalTensor<T2> betaInUb = betaQueue.template DeQue<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.template DeQue<T2>();
        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.AllocTensor<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.AllocTensor<T2>();
        __ubuf__ T2* betaInUbAddr = (__ubuf__ T2*)betaInUb.GetPhyAddr();
        __ubuf__ T2* gammaInUbAddr = (__ubuf__ T2*)gammaInUb.GetPhyAddr();
        __ubuf__ T2* runningMeanOutUbAddr = (__ubuf__ T2*)runningMeanOutUb.GetPhyAddr();
        __ubuf__ T2* runningVarOutUbAddr = (__ubuf__ T2*)runningVarOutUb.GetPhyAddr();

        LocalTensor<T2> runningMeanInUb;
        LocalTensor<T2> runningVarInUb;
        __ubuf__ T2* runningMeanInUbAddr = nullptr;
        __ubuf__ T2* runningVarInUbAddr = nullptr;

        if (this->useRunningMeanVar) {
            runningMeanInUb = runningMeanInQueue.template DeQue<T2>();
            runningVarInUb = runningVarInQueue.template DeQue<T2>();
            runningMeanInUbAddr = (__ubuf__ T2*)runningMeanInUb.GetPhyAddr();
            runningVarInUbAddr = (__ubuf__ T2*)runningVarInUb.GetPhyAddr();
        }

        uint16_t currentANumU16 = static_cast<uint16_t>(currentANum);
        uint16_t aLoop = ops::CeilDiv(currentANumU16, VL_FP32);
        float besselCorrection = this->besselCorrectionFactor;
        float m = this->momentum;
        float oneSubM = this->oneSubMomentum;
        float epsilonTmp = this->epsilon;
        if (useRunningMeanVar) {
            asc_vf_call<RunningMeanVarRstdVF<T2, true>>(
                batchMeanOutUbAddr, batchRstdOutUbAddr, runningMeanInUbAddr, runningVarInUbAddr, runningMeanOutUbAddr,
                runningVarOutUbAddr, aLoop, besselCorrection, m, oneSubM, epsilonTmp, currentANumU16);
        } else {
            asc_vf_call<RunningMeanVarRstdVF<T2, false>>(
                batchMeanOutUbAddr, batchRstdOutUbAddr, runningMeanInUbAddr, runningVarInUbAddr, runningMeanOutUbAddr,
                runningVarOutUbAddr, aLoop, besselCorrection, m, oneSubM, epsilonTmp, currentANumU16);
        }
        QueueOperateAfterMeanVar(runningMeanInUb, runningVarInUb, batchMeanOutUb, batchRstdOutUb, runningMeanOutUb,
                                 runningVarOutUb);

        CopyOutRunningMeanVar(aOffset, currentANum);
        uint16_t rLoopCount = this->r1;
        uint16_t aLoopCount = ops::CeilDiv(currentANumU16, VL_FP32);
        uint32_t rStride = currentANumAlign;
        asc_vf_call<RaFullReduceNormalizeVF<T1, T2>>(xFp32InUbAddr, yInUbAddr, betaInUbAddr, gammaInUbAddr,
                                                     batchMeanOutUbAddr, batchRstdOutUbAddr, rLoopCount, aLoopCount,
                                                     rStride, currentANumU16);
        QueueOperateAfterNormalize(xInUb, betaInUb, gammaInUb, yInUb);
        CopyOutY(aOffset, currentANum);
        CopyOutBatchMeanRstd(aOffset, currentANum);
    }

    __aicore__ inline void QueueOperateAfterMeanVar(LocalTensor<T2>& runningMeanInUb, LocalTensor<T2>& runningVarInUb,
                                                    LocalTensor<float>& batchMeanOutUb,
                                                    LocalTensor<float>& batchRstdOutUb,
                                                    LocalTensor<T2>& runningMeanOutUb, LocalTensor<T2>& runningVarOutUb)
    {
        if (this->useRunningMeanVar) {
            runningMeanInQueue.FreeTensor(runningMeanInUb);
            runningVarInQueue.FreeTensor(runningVarInUb);
        }
        batchMeanQueue.EnQue(batchMeanOutUb);
        batchRstdQueue.EnQue(batchRstdOutUb);
        runningMeanOutQueue.EnQue(runningMeanOutUb);
        runningVarOutQueue.EnQue(runningVarOutUb);
    }

    __aicore__ inline void QueueOperateAfterNormalize(LocalTensor<T1>& xInUb, LocalTensor<T2>& betaInUb,
                                                      LocalTensor<T2>& gammaInUb, LocalTensor<T1>& yInUb)
    {
        xQueue.FreeTensor(xInUb);
        betaQueue.FreeTensor(betaInUb);
        gammaQueue.FreeTensor(gammaInUb);
        yQueue.EnQue(yInUb);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T1> xInUb = xQueue.AllocTensor<T1>();
        if (currentANum * sizeof(T1) <= NDDMA_THRESHOLD) {
            T1 constValue = 0;
            static constexpr NdDmaConfig config = {false};

            NdDmaLoopInfo<NDDMA_DIM_NUM> loopInfo;
            loopInfo.loopSize[0] = currentANum;
            loopInfo.loopSrcStride[0] = 1;
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopLpSize[0] = 0;
            loopInfo.loopRpSize[0] = 0;

            loopInfo.loopSize[1] = this->r1;
            loopInfo.loopSrcStride[1] = this->a;
            loopInfo.loopDstStride[1] = currentANumAlign;
            loopInfo.loopLpSize[1] = 0;
            loopInfo.loopRpSize[1] = 0;
            NdDmaParams<T1, NDDMA_DIM_NUM> paramsMain = {loopInfo, constValue};
            DataCopy<T1, NDDMA_DIM_NUM, config>(xInUb, xGm[offset], paramsMain);
        } else {
            DataCopyPadExtParams<T1> dataCopyPadExtParams;
            dataCopyPadExtParams.isPad = (currentANum != currentANumAlign);
            dataCopyPadExtParams.leftPadding = 0;
            // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
            dataCopyPadExtParams.rightPadding = 0;
            dataCopyPadExtParams.paddingValue = 0;
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = this->r1;
            copyInParams.blockLen = currentANum * sizeof(T1);
            copyInParams.srcStride = (this->a - currentANum) * sizeof(T1);
            copyInParams.dstStride = 0;
            DataCopyPad(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
        }
        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopyInGammaBeta(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> betaInUb = betaQueue.AllocTensor<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.AllocTensor<T2>();
        DataCopyPadExtParams<T2> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(betaInUb, betaGm[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(gammaInUb, gammaGm[offset], copyInParams, dataCopyPadExtParams);
        betaQueue.EnQue(betaInUb);
        gammaQueue.EnQue(gammaInUb);
    }

    __aicore__ inline void CopyInRunningMeanVar(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> runningMeanInUb = runningMeanInQueue.AllocTensor<T2>();
        LocalTensor<T2> runningVarInUb = runningVarInQueue.AllocTensor<T2>();
        DataCopyPadExtParams<T2> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanInUb, runningMeanGm[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(runningVarInUb, runningVarGm[offset], copyInParams, dataCopyPadExtParams);
        runningMeanInQueue.EnQue(runningMeanInUb);
        runningVarInQueue.EnQue(runningVarInUb);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T1> yOutUb = yQueue.template DeQue<T1>();

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = this->r1;
        copyInParams.blockLen = currentANum * sizeof(T1);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->a - currentANum) * sizeof(T1);
        DataCopyPad(yGm[offset], yOutUb, copyInParams);
        yQueue.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutBatchMeanRstd(int64_t offset, int64_t currentANum)
    {
        LocalTensor<float> batchMeanInUb = batchMeanQueue.template DeQue<float>();
        LocalTensor<float> batchRstdInUb = batchRstdQueue.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(batchMeanGm[offset], batchMeanInUb, copyInParams);
        DataCopyPad(batchRstdGm[offset], batchRstdInUb, copyInParams);
        batchMeanQueue.FreeTensor(batchMeanInUb);
        batchRstdQueue.FreeTensor(batchRstdInUb);
    }

    __aicore__ inline void CopyOutRunningMeanVar(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.template DeQue<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.template DeQue<T2>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanOutGm[offset], runningMeanOutUb, copyInParams);
        DataCopyPad(runningVarOutGm[offset], runningVarOutUb, copyInParams);
        runningMeanOutQueue.FreeTensor(runningMeanOutUb);
        runningVarOutQueue.FreeTensor(runningVarOutUb);
    }

    __aicore__ inline void CalculateMean(__ubuf__ float* xInUb, __ubuf__ T1* yInUb, __ubuf__ float* batchMeanInUbAddr,
                                         int64_t currentA)
    {
        if (this->r1 <= SCALE_COEF_TWO) {
            uint32_t rStride = (((currentA * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T1);
            uint16_t rLoopCount = this->r1;
            float n = static_cast<float>(1) / static_cast<float>(this->r1);
            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));

            asc_vf_call<RaFullReduceMeanRLessThan2VF>(xInUb, batchMeanInUbAddr, rStride, rLoopCount, aLoopCount, n,
                                                      currentA);
        } else if (this->r1 <= SCALE_COEF_FOUR) {
            uint32_t remainderOffset = SCALE_COEF_TWO * currentANumAlign;
            uint32_t aLength = currentANumAlign;
            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;

            uint16_t remainderTailCount = this->r1 - SCALE_COEF_TWO;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceMeanRLessThan4VF>(xInUb, batchMeanInUbAddr, aLength, validNumInXUb,
                                                      remainderTailOffset0, remainderTailOffset1, aLoopCount, n,
                                                      nCorrection, currentA);
        } else if (this->r1 <= SCALE_COEF_EIGHT) {
            uint32_t remainderOffset = SCALE_COEF_FOUR * currentANumAlign;
            uint32_t aLength = currentANumAlign;
            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;

            uint16_t remainderTailCount = this->r1 - SCALE_COEF_FOUR;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;
            uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                             remainderOffset + ROW_TWO_OFFSET * aLength;
            uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderOffset + ROW_THREE_OFFSET * aLength;

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceMeanRLessThan8VF>(xInUb, batchMeanInUbAddr, aLength, validNumInXUb,
                                                      remainderTailOffset0, remainderTailOffset1, remainderTailOffset2,
                                                      remainderTailOffset3, aLoopCount, n, nCorrection, currentA);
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

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceMeanRMoreThan8VF<T1>>(
                xInUb, yInUb, batchMeanInUbAddr, remainderLoopCount, quotientLoopCount, remainderOffset, baseLineOffset,
                aLength, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, validNumInXUb, n, nCorrection,
                quotientTailOffset, remainderTailOffset, remainderTailOffset0, remainderTailOffset1,
                remainderTailOffset2, remainderTailOffset3, remainderTailOffset4, remainderTailOffset5,
                remainderTailOffset6, remainderTailOffset7, aLoopCount, currentA);
        }
    }

    __aicore__ inline void CalculateVar(__ubuf__ float* xInUb, __ubuf__ T1* yInUb, __ubuf__ float* batchMeanInUbAddr,
                                        __ubuf__ float* batchRstdInUbAddr, int64_t currentA)
    {
        if (this->r1 <= SCALE_COEF_TWO) {
            uint32_t rStride = (((currentA * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T1);
            uint16_t rLoopCount = this->r1;
            float n = static_cast<float>(1) / static_cast<float>(this->r1);
            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));

            asc_vf_call<RaFullReduceVarRLessThan2VF>(xInUb, batchMeanInUbAddr, batchRstdInUbAddr, rStride, rLoopCount,
                                                     aLoopCount, n, currentA);
        } else if (this->r1 <= SCALE_COEF_FOUR) {
            uint32_t remainderOffset = SCALE_COEF_TWO * currentANumAlign;
            uint32_t aLength = currentANumAlign;
            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;

            uint16_t remainderTailCount = this->r1 - SCALE_COEF_TWO;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceVarRLessThan4VF>(xInUb, batchMeanInUbAddr, batchRstdInUbAddr, aLength,
                                                     validNumInXUb, remainderTailOffset0, remainderTailOffset1,
                                                     aLoopCount, n, nCorrection, currentA);
        } else if (this->r1 <= SCALE_COEF_EIGHT) {
            uint32_t remainderOffset = SCALE_COEF_FOUR * currentANumAlign;
            uint32_t aLength = currentANumAlign;
            uint32_t validNumInXUb = this->r1 * currentANumAlign;

            float n = this->nFactor;
            float nCorrection = this->nCorrectionFactor;

            uint16_t remainderTailCount = this->r1 - SCALE_COEF_FOUR;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;
            uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                             remainderOffset + ROW_TWO_OFFSET * aLength;
            uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderOffset + ROW_THREE_OFFSET * aLength;

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceVarRLessThan8VF>(
                xInUb, batchMeanInUbAddr, batchRstdInUbAddr, aLength, validNumInXUb, remainderTailOffset0,
                remainderTailOffset1, remainderTailOffset2, remainderTailOffset3, aLoopCount, n, nCorrection, currentA);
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

            uint16_t aLoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            asc_vf_call<RaFullReduceVarRMoreThan8VF<T1>>(
                xInUb, yInUb, batchMeanInUbAddr, batchRstdInUbAddr, remainderLoopCount, quotientLoopCount,
                remainderOffset, baseLineOffset, aLength, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                validNumInXUb, n, nCorrection, quotientTailOffset, remainderTailOffset, remainderTailOffset0,
                remainderTailOffset1, remainderTailOffset2, remainderTailOffset3, remainderTailOffset4,
                remainderTailOffset5, remainderTailOffset6, remainderTailOffset7, aLoopCount, currentA);
        }
    }

    /* global memory address */
    GlobalTensor<T1> xGm;
    GlobalTensor<T2> betaGm;
    GlobalTensor<T2> gammaGm;
    GlobalTensor<T2> runningMeanGm;
    GlobalTensor<T2> runningVarGm;

    GlobalTensor<T1> yGm;
    GlobalTensor<float> batchMeanGm;
    GlobalTensor<float> batchRstdGm;
    GlobalTensor<T2> runningMeanOutGm;
    GlobalTensor<T2> runningVarOutGm;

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

    static constexpr int64_t SCALE_COEF_TWO = 2;
    static constexpr int64_t SCALE_COEF_FOUR = 4;
    static constexpr int64_t SCALE_COEF_EIGHT = 8;
    static constexpr int64_t NDDMA_DIM_NUM = 2;

    static constexpr uint16_t ROW_ZERO = 0;
    static constexpr uint16_t ROW_ONE = 1;
    static constexpr uint16_t ROW_TWO = 2;
    static constexpr uint16_t ROW_THREE = 3;
    static constexpr uint16_t ROW_FOUR = 4;
    static constexpr uint16_t ROW_FIVE = 5;
    static constexpr uint16_t ROW_SIX = 6;
    static constexpr uint16_t ROW_SEVEN = 7;

    static constexpr uint32_t ROW_TWO_OFFSET = 2;
    static constexpr uint32_t ROW_THREE_OFFSET = 3;
    static constexpr uint32_t ROW_FOUR_OFFSET = 4;
    static constexpr uint32_t ROW_FIVE_OFFSET = 5;
    static constexpr uint32_t ROW_SIX_OFFSET = 6;
    static constexpr uint32_t ROW_SEVEN_OFFSET = 7;
    static constexpr float POS_INF = 3.40282366920938E+38;

    float epsilon = 1e-5;
    float momentum = 0.1;
    float besselCorrectionFactor;
    float oneSubMomentum;
    float nFactor;
    float nCorrectionFactor;

    bool useRunningMeanVar = true;

    /* ascendc variable */
    TPipe* pipe;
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

private:
    static __simd_vf__ inline void RaFullReduceMeanRLessThan2VF(__ubuf__ float* xInUb,
                                                                __ubuf__ float* batchMeanInUbAddr, uint32_t rStride,
                                                                uint16_t rLoopCount, uint16_t aLoopCount, float n,
                                                                int64_t currentA)
    {
        RegTensor<float> xld;
        RegTensor<float> xmuls;
        RegTensor<float> sum;

        MaskReg pregLoop;
        uint32_t sreg0 = currentA;
        for (uint16_t k = 0; k < aLoopCount; k++) {
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(sum, 0.0, pregLoop);
            for (uint16_t i = 0; i < rLoopCount; i++) {
                LoadAlign(xld, (xInUb + static_cast<uint32_t>(i * rStride + k * VL_FP32)));
                Muls(xmuls, xld, n, pregLoop);
                Add(sum, sum, xmuls, pregLoop);
            }
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
            StoreAlign(batchMeanInUbAddr, sum, arOff3, pregLoop);
        }
    }

    static __simd_vf__ inline void RaFullReduceMeanRLessThan4VF(__ubuf__ float* xInUb,
                                                                __ubuf__ float* batchMeanInUbAddr, uint32_t aLength,
                                                                uint32_t validNumInXUb, uint32_t remainderTailOffset0,
                                                                uint32_t remainderTailOffset1, uint16_t aLoopCount,
                                                                float n, float nCorrection, int64_t currentA)
    {
        RegTensor<float> x1;
        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> zero;
        Duplicate(zero, 0.0, pregMain);

        MaskReg pregLoop;
        uint32_t sreg0 = currentA;
        for (uint16_t k = 0; k < aLoopCount; k++) {
            pregLoop = UpdateMask<float>(sreg0);
            uint32_t aLoopOffset = k * VL_FP32;
            StoreAlign((xInUb + validNumInXUb + aLoopOffset), zero, pregLoop);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RaFullReduceTwoRowAddForMeanWithTail(x1, xInUb, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                                 aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem,
                                                 nextRow, remNextRow, n);
            Muls(x1, x1, nCorrection, pregLoop);
            StoreAlign((batchMeanInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }

    static __simd_vf__ inline void RaFullReduceMeanRLessThan8VF(
        __ubuf__ float* xInUb, __ubuf__ float* batchMeanInUbAddr, uint32_t aLength, uint32_t validNumInXUb,
        uint32_t remainderTailOffset0, uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
        uint32_t remainderTailOffset3, uint16_t aLoopCount, float n, float nCorrection, int64_t currentA)
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> zero;
        Duplicate(zero, 0.0, pregMain);

        MaskReg pregLoop;
        uint32_t sreg0 = currentA;
        for (uint16_t k = 0; k < aLoopCount; k++) {
            pregLoop = UpdateMask<float>(sreg0);
            uint32_t aLoopOffset = k * VL_FP32;
            StoreAlign((xInUb + validNumInXUb + aLoopOffset), zero, pregLoop);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RaFullReduceTwoRowAddForMeanWithTail(x1, xInUb, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                                 aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem,
                                                 nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForMeanWithTail(x2, xInUb, pregLoop, ROW_TWO_OFFSET * aLength + aLoopOffset,
                                                 remainderTailOffset2 + aLoopOffset,
                                                 ROW_THREE_OFFSET * aLength + aLoopOffset,
                                                 remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            Muls(x1, x1, nCorrection, pregLoop);
            StoreAlign((batchMeanInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }

    static __simd_vf__ inline void RaFullReduceVarRLessThan2VF(__ubuf__ float* xInUb, __ubuf__ float* batchMeanInUbAddr,
                                                               __ubuf__ float* batchRstdOutUbAddr, uint32_t rStride,
                                                               uint16_t rLoopCount, uint16_t aLoopCount, float n,
                                                               int64_t currentA)
    {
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
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
            LoadAlign(mean, batchMeanInUbAddr, arOff4);
            for (uint16_t i = 0; i < rLoopCount; i++) {
                LoadAlign(xld, (xInUb + static_cast<uint32_t>(i * rStride + k * VL_FP32)));
                Sub(xsub, xld, mean, pregLoop);
                Mul(xpow, xsub, xsub, pregLoop);
                Muls(xmuls, xpow, n, pregLoop);
                Add(sum, sum, xmuls, pregLoop);
            }
            AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
            StoreAlign(batchRstdOutUbAddr, sum, arOff5, pregLoop);
        }
    }

    static __simd_vf__ inline void RaFullReduceVarRLessThan4VF(__ubuf__ float* xInUb, __ubuf__ float* batchMeanInUbAddr,
                                                               __ubuf__ float* batchRstdOutUbAddr, uint32_t aLength,
                                                               uint32_t validNumInXUb, uint32_t remainderTailOffset0,
                                                               uint32_t remainderTailOffset1, uint16_t aLoopCount,
                                                               float n, float nCorrection, int64_t currentA)
    {
        RegTensor<float> x1;
        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;
        RegTensor<float> mean;

        MaskReg pregLoop;
        uint32_t sreg0 = currentA;
        for (uint16_t k = 0; k < aLoopCount; k++) {
            pregLoop = UpdateMask<float>(sreg0);
            uint32_t aLoopOffset = k * VL_FP32;
            LoadAlign(mean, (batchMeanInUbAddr + aLoopOffset));
            StoreAlign((xInUb + validNumInXUb + aLoopOffset), mean, pregLoop);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RaFullReduceTwoRowAddForVarWithTail(x1, xInUb, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                                aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, mean, rem,
                                                nextRow, remNextRow, n);
            Muls(x1, x1, nCorrection, pregLoop);
            StoreAlign((batchRstdOutUbAddr + aLoopOffset), x1, pregLoop);
        }
    }

    static __simd_vf__ inline void RaFullReduceVarRLessThan8VF(__ubuf__ float* xInUb, __ubuf__ float* batchMeanInUbAddr,
                                                               __ubuf__ float* batchRstdOutUbAddr, uint32_t aLength,
                                                               uint32_t validNumInXUb, uint32_t remainderTailOffset0,
                                                               uint32_t remainderTailOffset1,
                                                               uint32_t remainderTailOffset2,
                                                               uint32_t remainderTailOffset3, uint16_t aLoopCount,
                                                               float n, float nCorrection, int64_t currentA)
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;
        RegTensor<float> mean;

        MaskReg pregLoop;
        uint32_t sreg0 = currentA;
        for (uint16_t k = 0; k < aLoopCount; k++) {
            pregLoop = UpdateMask<float>(sreg0);
            uint32_t aLoopOffset = k * VL_FP32;
            LoadAlign(mean, (batchMeanInUbAddr + aLoopOffset));
            StoreAlign((xInUb + validNumInXUb + aLoopOffset), mean, pregLoop);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RaFullReduceTwoRowAddForVarWithTail(x1, xInUb, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                                aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, mean, rem,
                                                nextRow, remNextRow, n);
            RaFullReduceTwoRowAddForVarWithTail(x2, xInUb, pregLoop, ROW_TWO_OFFSET * aLength + aLoopOffset,
                                                remainderTailOffset2 + aLoopOffset,
                                                ROW_THREE_OFFSET * aLength + aLoopOffset,
                                                remainderTailOffset3 + aLoopOffset, mean, rem, nextRow, remNextRow, n);
            Add(x1, x1, x2, pregLoop);
            Muls(x1, x1, nCorrection, pregLoop);
            StoreAlign((batchRstdOutUbAddr + aLoopOffset), x1, pregLoop);
        }
    }
};
} // namespace BatchNormOps

#endif // NORM_BATCH_NORM_RA_FULL_REDUCE_H
