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
 * \file situ_glu_kernel.h
 * \brief SituGlu Arch35 (Ascend 950) regbase VF kernel.
 *
 * y = beta * tanh(gate / beta) * sigmoid(gate) * up'  (up' = linear_beta * tanh(up / linear_beta)
 * when linear_beta > 0, else up), optionally scaled per row by weight and truncated to the first
 * realBs = min(sum(group_index), bs) rows. high_precision = false rounds the activated branch (and
 * the linear-beta up branch) to the input dtype before the final multiply, emulating the unfused
 * execution; for float32 input the rounding is the identity.
 */

#ifndef SITU_GLU_KERNEL_H
#define SITU_GLU_KERNEL_H

#include "kernel_operator.h"

namespace SituGluOp {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr int32_t VL_FP32 = 64;
constexpr uint32_t REPEAT_SIZE = 256;
constexpr uint16_t FOUR_UNFOLD = 4;

__aicore__ inline int32_t CeilDiv(int32_t a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CeilAlign(int32_t a, int b) { return CeilDiv(a, b) * b; }

template <typename T>
__aicore__ inline int32_t RoundUp(int32_t num)
{
    int32_t elemNum = BLOCK_SIZE / sizeof(T);
    return CeilAlign(num, elemNum);
}

constexpr AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__simd_callee__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg pregLoop, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src + srcOffset);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputData(__ubuf__ T* dst, RegTensor<float>& src, MaskReg pregLoop,
                                            uint32_t dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dst + dstOffset, src, pregLoop);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        Cast<T, float, castTraitB322B16Even>(tmp, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + dstOffset, tmp, pregLoop);
    }
}

// 高精度 Exp/Div 模式：默认 INTRINSIC 在 fp32 下相对误差约 2^-9 级（激活链路会放大到输出），
// 与高精度 golden/竞品不可比；PRECISION_1ULP 档把单算子压到 1 ulp。
static constexpr AscendC::Reg::ExpSpecificMode kExpHighPrecision = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                    AscendC::ExpAlgo::PRECISION_1ULP_FTZ_FALSE};
static constexpr AscendC::Reg::DivSpecificMode kDivHighPrecision = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                    AscendC::DivAlgo::PRECISION_1ULP_FTZ_FALSE};
// T=float 用 1-ulp 档（fp32 输出无量化掩护，精度即收益）；T=fp16/bf16 用 INTRINSIC 快档
// （输出舍入 2^-8/2^-11 远大于快档误差，精度无损且保持矢量吞吐）。
template <typename T>
__simd_callee__ inline void VFExpHP(RegTensor<float>& dst, RegTensor<float>& src, MaskReg preg)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::Exp<float, &kExpHighPrecision>(dst, src, preg);
    } else {
        AscendC::Reg::Exp(dst, src, preg);
    }
}

template <typename T>
__simd_callee__ inline void VFDivHP(RegTensor<float>& dst, RegTensor<float>& src0, RegTensor<float>& src1, MaskReg preg)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::Div<float, &kDivHighPrecision>(dst, src0, src1, preg);
    } else {
        AscendC::Reg::Div(dst, src0, src1, preg);
    }
}

// 数值稳定的 tanh(z)：
// - |z| >= 0.25: (e^{2z}-1)/(e^{2z}+1)，2z 截断到 80 防 exp 溢出（此时 tanh 在 fp32 下精确为 1）；
//   该区间分子 >= e^0.5-1 = 0.65，1-ulp exp 的绝对误差不会放大。
// - |z| < 0.25: Taylor 到 z^7（tanh z = z - z^3/3 + 2z^5/15 - 17z^7/315），避免 e^{2z}-1 在
//   z→0 处的灾难性消减（余项 ~0.02*z^8，|z|=0.25 时 rel err ~3e-7）。
// dst 与 z 不可同名。
template <typename T>
__simd_callee__ inline void VFTanhStable(RegTensor<float>& dst, RegTensor<float>& z, MaskReg preg)
{
    RegTensor<float> t;
    RegTensor<float> p;
    RegTensor<float> az;
    MaskReg smallMask;
    // 大值路径：th = (e^{2z}-1)/(e^{2z}+1)；2z 双向截断到 [-80, 80]
    // （|tanh| 在 2|z|>17 时 fp32 下精确为 1，截断不改变结果；避免 exp 溢出/深负档硬件异常）。
    Muls(t, z, static_cast<float>(2.0f), preg);
    Mins(t, t, static_cast<float>(80.0f), preg);
    Maxs(t, t, static_cast<float>(-80.0f), preg);
    VFExpHP<T>(t, t, preg);
    Adds(p, t, static_cast<float>(1.0f), preg);
    Adds(t, t, static_cast<float>(-1.0f), preg);
    VFDivHP<T>(dst, t, p, preg);
    // 小值路径：Taylor 多项式
    Abs(az, z, preg);
    Compares<float, CMPMODE::LT>(smallMask, az, static_cast<float>(0.25f), preg);
    Mul(p, z, z, preg); // z^2
    Muls(t, p, static_cast<float>(-17.0f / 315.0f), preg);
    Adds(t, t, static_cast<float>(2.0f / 15.0f), preg);
    Mul(t, t, p, preg);
    Adds(t, t, static_cast<float>(-1.0f / 3.0f), preg);
    Mul(t, t, p, preg);
    Adds(t, t, static_cast<float>(1.0f), preg);
    Mul(t, t, z, preg); // t = z * (1 + z^2*(-1/3 + z^2*(2/15 - 17/315*z^2)))
    Select<float>(dst, t, dst, smallMask);
}

// 数值稳定的 sigmoid(g)，分段避免两端的精度陷阱：
// - g >= 0: 0.5*(1+tanh(g/2))（tanh 走 VFTanhStable；1+tanh 两端同号无消减）；
// - g < 0:  e^g/(1+e^g)（e^g 小值无消减；g 截断到 -80，更深处结果 < 2e-35 对输出无影响）。
// dst 与 g/tmp 不可同名。
template <typename T>
__simd_callee__ inline void VFSigmoidStable(RegTensor<float>& dst, RegTensor<float>& g, RegTensor<float>& tmp,
                                            MaskReg preg)
{
    MaskReg posMask;
    // g >= 0 路径
    Muls(tmp, g, static_cast<float>(0.5f), preg);
    VFTanhStable<T>(dst, tmp, preg);
    Adds(dst, dst, static_cast<float>(1.0f), preg);
    Muls(dst, dst, static_cast<float>(0.5f), preg);
    // g < 0 路径
    Maxs(tmp, g, static_cast<float>(-80.0f), preg);
    VFExpHP<T>(tmp, tmp, preg);
    RegTensor<float> s2;
    Adds(s2, tmp, static_cast<float>(1.0f), preg);
    VFDivHP<T>(s2, tmp, s2, preg);
    Compares<float, CMPMODE::GE>(posMask, g, static_cast<float>(0.0f), preg);
    Select<float>(dst, dst, s2, posMask);
}

// fp32 -> T -> fp32 round trip (RNE), identity for float32. Emulates the unfused path where the
// activated tensor is materialized in the input dtype before the following multiply.
template <typename T>
__simd_callee__ inline void RoundToInput(RegTensor<float>& v, MaskReg pregLoop)
{
    if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> packed;
        Cast<T, float, castTraitB322B16Even>(packed, v, pregLoop);
        Cast<float, T, castTraitB162B32Even>(v, packed, pregLoop);
    }
}

// situ branch: situ_a = beta * tanh(gate / beta) * sigmoid(gate)。
// tanh 走 VFTanhStable，sigmoid 走 VFSigmoidStable（两个分段稳定实现，见函数注释）。
// branch 与 gate/tmp 不可同名。
template <typename T, bool lowPrecision>
__simd_callee__ inline void VFSituBranch(RegTensor<float>& branch, RegTensor<float>& gate, RegTensor<float>& tmp,
                                         MaskReg pregLoop, float invBeta, float beta)
{
    // 先算 sigmoid(gate) 存入 branch（gate 随后释放给 tanh 主链复用）。
    VFSigmoidStable<T>(branch, gate, tmp, pregLoop);
    Muls(tmp, gate, invBeta, pregLoop); // z = gate / beta
    VFTanhStable<T>(gate, tmp, pregLoop);
    Muls(gate, gate, beta, pregLoop);
    Mul(branch, branch, gate, pregLoop);
    if constexpr (lowPrecision) {
        RoundToInput<T>(branch, pregLoop);
    }
}

// linear-beta up branch: up' = linear_beta * tanh(up / linear_beta)。
template <typename T, bool lowPrecision>
__simd_callee__ inline void VFLinearBetaBranch(RegTensor<float>& upBranch, RegTensor<float>& up, RegTensor<float>& tmp,
                                               MaskReg pregLoop, float invAlpha, float alpha)
{
    Muls(tmp, up, invAlpha, pregLoop); // z = up / alpha
    VFTanhStable<T>(upBranch, tmp, pregLoop);
    Muls(upBranch, upBranch, alpha, pregLoop);
    if constexpr (lowPrecision) {
        RoundToInput<T>(upBranch, pregLoop);
    }
}

template <typename T, bool hasWeight = false, bool lowPrecision = false, bool hasLinearBeta = false>
__simd_vf__ inline void VFSituGlu(__ubuf__ T* yLocalAddr, __ubuf__ T* gateLocalAddr, __ubuf__ T* upLocalAddr,
                                  __ubuf__ float* weightLocalAddr, uint16_t loopCount, uint32_t sregNum,
                                  uint32_t curColNumAlign, const uint16_t curRowNum, float invBeta, float beta,
                                  float invAlpha, float alpha)
{
    RegTensor<float> weight;
    RegTensor<float> gate;
    RegTensor<float> up;
    RegTensor<float> upBranch;
    RegTensor<float> branch;
    RegTensor<float> tmp;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < curRowNum; i++) {
        if constexpr (hasWeight) {
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(weight, weightLocalAddr + i);
        }
        uint32_t sreg = sregNum;
        for (uint16_t j = 0; j < loopCount; j++) {
            pregLoop = UpdateMask<float>(sreg);
            const uint32_t offset = j * VL_FP32 + i * curColNumAlign;
            LoadInputData<T>(gate, gateLocalAddr, pregLoop, offset);
            LoadInputData<T>(up, upLocalAddr, pregLoop, offset);
            VFSituBranch<T, lowPrecision>(branch, gate, tmp, pregLoop, invBeta, beta);
            if constexpr (hasLinearBeta) {
                VFLinearBetaBranch<T, lowPrecision>(upBranch, up, tmp, pregLoop, invAlpha, alpha);
                Mul(branch, branch, upBranch, pregLoop);
            } else {
                Mul(branch, branch, up, pregLoop);
            }
            if constexpr (hasWeight) {
                Mul(branch, branch, weight, pregLoop);
            }
            StoreOutputData<T>(yLocalAddr, branch, pregLoop, offset);
        }
    }
}

template <typename T, bool hasWeight = false, bool lowPrecision = false, bool hasLinearBeta = false>
__aicore__ inline void VFSituGluDispatch(const LocalTensor<T>& yLocal, const LocalTensor<T>& gateLocal,
                                         const LocalTensor<T>& upLocal, const LocalTensor<float>& weightLocal,
                                         const uint16_t curRowNum, const uint32_t curColNum, float beta, float alpha)
{
    __ubuf__ T* yLocalAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* gateLocalAddr = (__ubuf__ T*)gateLocal.GetPhyAddr();
    __ubuf__ T* upLocalAddr = (__ubuf__ T*)upLocal.GetPhyAddr();
    __ubuf__ float* weightLocalAddr = hasWeight ? (__ubuf__ float*)weightLocal.GetPhyAddr() : nullptr;
    uint16_t loopCount = CeilDiv(curColNum, VL_FP32);
    uint32_t curColNumAlign = RoundUp<T>(curColNum);
    AscendC::VF_CALL<VFSituGlu<T, hasWeight, lowPrecision, hasLinearBeta>>(
        yLocalAddr, gateLocalAddr, upLocalAddr, weightLocalAddr, loopCount, curColNum, curColNumAlign, curRowNum,
        1.0f / beta, beta, 1.0f / alpha, alpha);
}

template <typename T>
__aicore__ inline void SituGluDispatcher(const LocalTensor<T>& yLocal, const LocalTensor<T>& gateLocal,
                                         const LocalTensor<T>& upLocal, const LocalTensor<float>& weightLocal,
                                         float beta, float alpha, const uint16_t curRowNum, const uint32_t curColNum,
                                         int32_t maskBit)
{
    switch (maskBit) {
        case 0b000:
            VFSituGluDispatch<T, false, false, false>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum,
                                                      beta, alpha);
            break;
        case 0b001:
            VFSituGluDispatch<T, true, false, false>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum,
                                                     beta, alpha);
            break;
        case 0b010:
            VFSituGluDispatch<T, false, true, false>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum,
                                                     beta, alpha);
            break;
        case 0b011:
            VFSituGluDispatch<T, true, true, false>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum, beta,
                                                    alpha);
            break;
        case 0b100:
            VFSituGluDispatch<T, false, false, true>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum,
                                                     beta, alpha);
            break;
        case 0b101:
            VFSituGluDispatch<T, true, false, true>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum, beta,
                                                    alpha);
            break;
        case 0b110:
            VFSituGluDispatch<T, false, true, true>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum, beta,
                                                    alpha);
            break;
        default:
            VFSituGluDispatch<T, true, true, true>(yLocal, gateLocal, upLocal, weightLocal, curRowNum, curColNum, beta,
                                                   alpha);
            break;
    }
}

// group_index (count mode) helpers, mirrored from swiglu_group_base.h: realBs = min(sum(group_index), bs).
template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexSmallVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t curColNum,
                                                   uint16_t vlLen, uint16_t loopCount)
{
    RegTensor<T> x;
    RegTensor<T> sum;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum, static_cast<T>(0), pregMain);
    uint32_t sreg = curColNum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x, xLocalAddr + i * vlLen);
        Adds(x, x, static_cast<T>(0), pregLoop);
        Add(sum, sum, x, pregMain);
    }
    Reduce<ReduceType::SUM>(sum, sum, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum, sum, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum, pregMerge);
}

template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexLargeVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t vlLen,
                                                   uint16_t fourLoopCount, uint16_t tailLoopNum, uint32_t tailReminder)
{
    RegTensor<T> x0;
    RegTensor<T> x1;
    RegTensor<T> x2;
    RegTensor<T> x3;
    RegTensor<T> sum0;
    RegTensor<T> sum1;
    RegTensor<T> sum2;
    RegTensor<T> sum3;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum0, static_cast<T>(0), pregMain);
    Duplicate(sum1, static_cast<T>(0), pregMain);
    Duplicate(sum2, static_cast<T>(0), pregMain);
    Duplicate(sum3, static_cast<T>(0), pregMain);
    MaskReg pregLoop;
    for (uint16_t i = 0; i < fourLoopCount; i++) {
        LoadAlign(x0, xLocalAddr + i * FOUR_UNFOLD * vlLen);
        Add(sum0, sum0, x0, pregMain);
        LoadAlign(x1, xLocalAddr + (i * FOUR_UNFOLD + 1) * vlLen);
        Add(sum1, sum1, x1, pregMain);
        LoadAlign(x2, xLocalAddr + (i * FOUR_UNFOLD + 2) * vlLen);
        Add(sum2, sum2, x2, pregMain);
        LoadAlign(x3, xLocalAddr + (i * FOUR_UNFOLD + 3) * vlLen);
        Add(sum3, sum3, x3, pregMain);
    }
    uint32_t sreg = tailReminder;
    for (uint16_t i = 0; i < tailLoopNum; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x0, xLocalAddr + (fourLoopCount * FOUR_UNFOLD + i) * vlLen);
        Adds(x0, x0, static_cast<T>(0), pregLoop);
        Add(sum0, sum0, x0, pregMain);
    }
    Add(sum0, sum0, sum1, pregMain);
    Add(sum2, sum2, sum3, pregMain);
    Add(sum0, sum0, sum2, pregMain);
    Reduce<ReduceType::SUM>(sum0, sum0, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum0, sum0, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum0, pregMerge);
}

template <typename T, bool withUbReduce = false>
__aicore__ inline void VFProcessGroupIndex(const LocalTensor<T>& yLocal, const LocalTensor<T>& xLocal,
                                           uint16_t curColNum)
{
    __ubuf__ T* yLocalAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    uint16_t vlLen = REPEAT_SIZE / sizeof(T);
    uint16_t loopCount = CeilDiv(curColNum, vlLen);
    uint16_t fullBlocks = curColNum / vlLen;
    uint16_t fourLoopCount = fullBlocks / FOUR_UNFOLD;
    uint16_t tailLoopNum = loopCount - fourLoopCount * FOUR_UNFOLD;
    uint32_t tailReminder = curColNum - fourLoopCount * vlLen * FOUR_UNFOLD;
    if (loopCount < FOUR_UNFOLD) {
        AscendC::VF_CALL<VFProcessGroupIndexSmallVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, curColNum, vlLen,
                                                                      loopCount);
    } else {
        AscendC::VF_CALL<VFProcessGroupIndexLargeVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, vlLen, fourLoopCount,
                                                                      tailLoopNum, tailReminder);
    }
}

template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen, uint32_t srcStride = 0)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCoptExtParams, dataCopyPadExtParams);
}

__aicore__ inline void SetDefaultBlockTiling(const SituGluTilingData* tilingData, int64_t& usedCoreNums,
                                             int64_t& rowOfFormerBlock, int64_t& rowOfTailBlock,
                                             int64_t& rowLoopOfFormerBlock, int64_t& rowLoopOfTailBlock,
                                             int64_t& tailRowFactorOfFormerBlock, int64_t& tailRowFactorOfTailBlock)
{
    rowOfFormerBlock = tilingData->rowOfFormerBlock;
    rowOfTailBlock = tilingData->rowOfTailBlock;
    rowLoopOfFormerBlock = tilingData->rowLoopOfFormerBlock;
    rowLoopOfTailBlock = tilingData->rowLoopOfTailBlock;
    tailRowFactorOfFormerBlock = tilingData->tailRowFactorOfFormerBlock;
    tailRowFactorOfTailBlock = tilingData->tailRowFactorOfTailBlock;
    usedCoreNums = GetBlockNum();
}

__aicore__ inline void SetGroupIndexBlockTiling(const SituGluTilingData* tilingData, int64_t realBs,
                                                int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                                int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                                int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                                int64_t& tailRowFactorOfTailBlock)
{
    if (realBs <= 0) {
        usedCoreNums = 0;
        return;
    }

    rowOfFormerBlock = CeilDiv(realBs, static_cast<int64_t>(tilingData->coreNumAll));
    usedCoreNums = CeilDiv(realBs, rowOfFormerBlock) < tilingData->coreNumAll ? CeilDiv(realBs, rowOfFormerBlock) :
                                                                                tilingData->coreNumAll;
    rowOfTailBlock = realBs - (usedCoreNums - 1) * rowOfFormerBlock;

    rowLoopOfFormerBlock = CeilDiv(rowOfFormerBlock, tilingData->rowFactor);
    rowLoopOfTailBlock = CeilDiv(rowOfTailBlock, tilingData->rowFactor);
    tailRowFactorOfFormerBlock = rowOfFormerBlock % tilingData->rowFactor == 0 ?
                                     tilingData->rowFactor :
                                     rowOfFormerBlock % tilingData->rowFactor;
    tailRowFactorOfTailBlock = rowOfTailBlock % tilingData->rowFactor == 0 ? tilingData->rowFactor :
                                                                             rowOfTailBlock % tilingData->rowFactor;
}

template <typename TBufPoolType>
__aicore__ inline void ProcessGroupIndexTiling(GM_ADDR groupIndex, const SituGluTilingData* tilingData,
                                               TBufPoolType& tBufPool, TQue<QuePosition::VECIN, 1>& groupIndexQue,
                                               TBuf<QuePosition::VECCALC>& groupIndexSumBuf,
                                               GlobalTensor<int64_t>& groupIndexGm, LocalTensor<int64_t>& groupSumLocal,
                                               bool& hasGroupIndex, int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                               int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                               int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                               int64_t& tailRowFactorOfTailBlock)
{
    if (groupIndex == nullptr) {
        SetDefaultBlockTiling(tilingData, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                              rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
        return;
    }

    hasGroupIndex = true;
    groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    tBufPool.InitBuffer(groupIndexQue, DOUBLE_BUFFER_NUM, RoundUp<int64_t>(tilingData->gFactor) * sizeof(int64_t));
    tBufPool.InitBuffer(groupIndexSumBuf, BLOCK_SIZE);
    groupSumLocal = groupIndexSumBuf.Get<int64_t>();
    for (int64_t idx = 0; idx < tilingData->gLoop; idx++) {
        int64_t curGFactor = (idx == tilingData->gLoop - 1) ? tilingData->tailGFactor : tilingData->gFactor;
        LocalTensor<int64_t> groupIndexLocal = groupIndexQue.template AllocTensor<int64_t>();
        CopyIn(groupIndexGm[idx * tilingData->gFactor], groupIndexLocal, 1, curGFactor);
        groupIndexQue.template EnQue(groupIndexLocal);
        groupIndexLocal = groupIndexQue.template DeQue<int64_t>();
        if (idx == 0) {
            VFProcessGroupIndex<int64_t, false>(groupSumLocal, groupIndexLocal, curGFactor);
        } else {
            VFProcessGroupIndex<int64_t, true>(groupSumLocal, groupIndexLocal, curGFactor);
        }
        groupIndexQue.template FreeTensor(groupIndexLocal);
    }
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    int64_t groupSum = groupSumLocal.GetValue(0);
    int64_t realBs = groupSum > tilingData->dimBatchSize ? tilingData->dimBatchSize : groupSum;
    SetGroupIndexBlockTiling(tilingData, realBs, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                             rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
    tBufPool.Reset();
}

template <typename T, AscendC::PaddingMode mode = AscendC::PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = nBurst;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = dstStride * sizeof(T);
    DataCopyPad<T, mode>(outputGm, outputTensor, dataCopyParams);
}

template <typename T>
class SituGluKernel {
public:
    __aicore__ inline SituGluKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y,
                                const SituGluTilingData* tilingDataPtr, TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        xGm.SetGlobalBuffer((__gm__ T*)x);
        yGm.SetGlobalBuffer((__gm__ T*)y);

        pipe->InitBufPool(tBufPool, tilingData->ubSize);
        ProcessGroupIndexTiling(groupIndex, tilingData, tBufPool, groupIndexQue, groupIndexSumBuf, groupIndexGm,
                                groupSumLocal, hasGroupIndex_, usedCoreNums, rowOfFormerBlock, rowOfTailBlock,
                                rowLoopOfFormerBlock, rowLoopOfTailBlock, tailRowFactorOfFormerBlock,
                                tailRowFactorOfTailBlock);

        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ float*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<float>(tilingData->rowFactor) * sizeof(float));
        }

        tBufPool.InitBuffer(gateQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        tBufPool.InitBuffer(upQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        lowPrecision_ = (tilingData->highPrecision == 0) && !IsSameType<T, float>::value;
        hasLinearBeta_ = (tilingData->linearBeta > 0.0f);
        // activateLeft == 1: gate is the front half [0, splitD); otherwise gate is the back half.
        gateHalfOffset_ = (tilingData->activateLeft == 1) ? 0 : tilingData->splitD;
        upHalfOffset_ = (tilingData->activateLeft == 1) ? tilingData->splitD : 0;
    }

    __aicore__ inline void Process()
    {
        if (tilingData->dimBatchSize == 0 || tilingData->splitD == 0) {
            // Empty input (zero row count or zero cut-dim extent): nothing to compute.
            return;
        }
        if (GetBlockIdx() >= usedCoreNums) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums - 1) ? rowLoopOfTailBlock : rowLoopOfFormerBlock;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums - 1) ? tailRowFactorOfTailBlock :
                                                                    tailRowFactorOfFormerBlock;
        int64_t rowGmBase = curBlockIdx * rowOfFormerBlock;
        int64_t gateGmBaseOffset = rowGmBase * tilingData->dim2H + gateHalfOffset_;
        int64_t upGmBaseOffset = rowGmBase * tilingData->dim2H + upHalfOffset_;
        int64_t yGmBaseOffset = rowGmBase * tilingData->splitD;
        int64_t weightGmBaseOffset = rowGmBase;
        int32_t maskBit = (hasLinearBeta_ << 2) | (lowPrecision_ << 1) | static_cast<int32_t>(hasWeight_);
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData->rowFactor;
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<float>();
                CopyIn(weightGm[weightGmBaseOffset + rowOuterIdx * tilingData->rowFactor], weightLocal, 1,
                       curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<float>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < tilingData->dLoop; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData->dLoop - 1) ? tilingData->tailDFactor :
                                                                           tilingData->dFactor;
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->dim2H +
                                      dLoopIdx * tilingData->dFactor;
                gateLocal = gateQue.template AllocTensor<T>();
                CopyIn(xGm[gateGmBaseOffset + xBaseOffset], gateLocal, curRowFactor, curDFactor,
                       tilingData->dim2H - curDFactor);
                gateQue.template EnQue(gateLocal);
                gateLocal = gateQue.template DeQue<T>();

                upLocal = upQue.template AllocTensor<T>();
                CopyIn(xGm[upGmBaseOffset + xBaseOffset], upLocal, curRowFactor, curDFactor,
                       tilingData->dim2H - curDFactor);
                upQue.template EnQue(upLocal);
                upLocal = upQue.template DeQue<T>();

                yLocal = yQue.template AllocTensor<T>();

                SituGluDispatcher<T>(yLocal, gateLocal, upLocal, weightLocal, tilingData->beta, tilingData->linearBeta,
                                     curRowFactor, curDFactor, maskBit);

                gateQue.template FreeTensor(gateLocal);
                upQue.template FreeTensor(upLocal);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T>();
                CopyOut(yLocal,
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                            dLoopIdx * tilingData->dFactor],
                        curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yQue.template FreeTensor(yLocal);
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

private:
    TPipe* pipe;
    const SituGluTilingData* tilingData;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> gateQue;
    TQue<QuePosition::VECIN, 1> upQue;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECIN, 1> weightQue;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TBufPool<QuePosition::VECCALC, 12> tBufPool;

    LocalTensor<T> gateLocal;
    LocalTensor<T> upLocal;
    LocalTensor<T> yLocal;
    LocalTensor<float> weightLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    bool hasWeight_ = false;
    bool lowPrecision_ = false;
    bool hasLinearBeta_ = false;
    int64_t gateHalfOffset_ = 0;
    int64_t upHalfOffset_ = 0;

    bool hasGroupIndex_ = false;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};

} // namespace SituGluOp

#endif // SITU_GLU_KERNEL_H
