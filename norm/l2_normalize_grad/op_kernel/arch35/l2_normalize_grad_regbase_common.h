/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been technically reviewed for functional accuracy.
 */

/*!
 * \file l2_normalize_grad_regbase_common.h
 * \brief L2NormalizeGrad arch35 (Ascend950 / regbase) common idioms.
 *
 * Shared constants + Reg helpers for the three DX templates.
 * Compute is done in fp32 (x/y/dy cast to fp32 on load, dx cast back on store),
 * matching the ascend910b reference (l2_normalize_grad.py) fp32 accumulation.
 */
#ifndef L2_NORMALIZE_GRAD_REGBASE_COMMON_H
#define L2_NORMALIZE_GRAD_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l2_normalize_grad_tiling_data.h"

namespace L2NormalizeGrad {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

namespace L2NormalizeGradRegbase {
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
} // namespace L2NormalizeGradRegbase

constexpr uint32_t V_LENGTH = L2NormalizeGradRegbase::GetVRegSize() / sizeof(float); // fp32 lanes per VL (=64)
constexpr uint32_t FLOAT_NUM_BLOCK = 8;                                              // fp32 elements per 32B block
constexpr uint32_t HALF_NUM_BLOCK = 16;                                              // fp16 elements per 32B block
constexpr uint32_t DB_NUM = 2;
constexpr uint32_t DEPTH_TWO = 2;
// ⚠️ 单次处理元素数(full_load 的 ubFactor / split_d 的 ubFactorD)**不在内核写死**:
// 由 host 从平台实际 ubSize 反推后经 tilingData.ubFactorElems 下发(见 host DeriveUbFactor)。
// 写死常量再拿 ubSize 去校验是本末倒置——平台 UB 变了就要么浪费要么越界。

// b16 (fp16) -> fp32 widening cast, zeroing masked-off lanes.
constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

// fp32 -> b16 (fp16) narrowing cast, round-to-nearest, zeroing masked-off lanes.
constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline T Min(T left, T right)
{
    return (left < right ? left : right);
}

// double-float (TwoSum) 补偿累加: (hi, lo) 携带舍入残差, 只在最终落 fp32 时舍一次,
// 使 s = sum(y*dy) 与 sum(x²) 达到正确舍入(组间顺序累加约 1 ULP 的偏差在对消点上
// 会放大成 1e-9 绝对误差, issue #56)。

constexpr float MAX_FINITE_FP32 = 3.402823466e+38F;
constexpr uint32_t DF_LO_OFFSET = 2U * static_cast<uint32_t>(V_LENGTH); // (hi,lo) 暂存槽里 lo 的起点
constexpr uint16_t HALF_DIV = 2U;
constexpr uint16_t DF_MIN_VEC_STRIDE = 8U; // UB 向量读需 32B 对齐 => stride 最小 8 个 fp32

// n = sqrt(sum(x*x)) 需正确舍入: 默认 SqrtAlgo::INTRINSIC 实测约 1 ULP 误差(会整体
// 变成 dx 的相对误差), PRECISION_0ULP_FTZ_FALSE 为库内高精度实现, 每行/每块只调一次。
constexpr SqrtSpecificMode SQRT_PRECISE_MODE = {MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};

// TwoSum: a + b 的精确二元表示, s 为舍入和, e 为残差, s + e == a + b(只含加减, 不受 FMA 收缩影响)。
__aicore__ inline void TwoSumVec(RegTensor<float>& sumReg, RegTensor<float>& errReg, RegTensor<float>& aReg,
                                 RegTensor<float>& bReg, MaskReg& mask)
{
    RegTensor<float> zReg, t1Reg, t2Reg, absReg, zeroReg;
    MaskReg finiteMask;
    Add(sumReg, aReg, bReg, mask);
    Sub(zReg, sumReg, aReg, mask);  // z  = s - a
    Sub(t1Reg, sumReg, zReg, mask); // t1 = s - z
    Sub(t1Reg, aReg, t1Reg, mask);  // t1 = a - (s - z)
    Sub(t2Reg, bReg, zReg, mask);   // t2 = b - z
    Add(errReg, t1Reg, t2Reg, mask);
    // 和溢出成 inf 时残差为 NaN, 加回去会污染结果; 残差非有限即置 0, 让 IEEE 语义自然传播。
    Abs(absReg, errReg, mask);
    Compares<float, CMPMODE::LE>(finiteMask, absReg, MAX_FINITE_FP32, mask);
    Duplicate(zeroReg, 0.0F, mask);
    Select(errReg, errReg, zeroReg, finiteMask);
}

// (hi, lo) += v
__aicore__ inline void DfAccumVec(RegTensor<float>& hiReg, RegTensor<float>& loReg, RegTensor<float>& vReg,
                                  MaskReg& mask)
{
    RegTensor<float> sReg, eReg;
    TwoSumVec(sReg, eReg, hiReg, vReg, mask);
    Add(eReg, eReg, loReg, mask);
    TwoSumVec(hiReg, loReg, sReg, eReg, mask);
}

// (hi, lo) += (hi2, lo2)
__aicore__ inline void DfAccumPairVec(RegTensor<float>& hiReg, RegTensor<float>& loReg, RegTensor<float>& hi2Reg,
                                      RegTensor<float>& lo2Reg, MaskReg& mask)
{
    RegTensor<float> sReg, eReg;
    TwoSumVec(sReg, eReg, hiReg, hi2Reg, mask);
    Add(eReg, eReg, loReg, mask);
    Add(eReg, eReg, lo2Reg, mask);
    TwoSumVec(hiReg, loReg, sReg, eReg, mask);
}

// 标量 double-float 累加: (hi, lo) += (h, l)。跨 chunk/跨核合并用, 同样只含加减。
__aicore__ inline void DfAccumScalar(float& hi, float& lo, float h, float l)
{
    float sVal = hi + h;
    float zVal = sVal - hi;
    float eVal = (hi - (sVal - zVal)) + (h - zVal);
    eVal = eVal + lo + l;
    // 残差非有限时丢弃(区间自比较同时判掉 NaN 与 ±inf)。
    // 两处都要判: 只清 eVal 不够, 和溢出成 inf 后 lo 的 (inf - inf) 仍会产出 NaN。
    if (!(eVal > -MAX_FINITE_FP32 && eVal < MAX_FINITE_FP32)) {
        eVal = 0.0f;
    }
    float hNew = sVal + eVal;
    float loNew = eVal - (hNew - sVal);
    if (!(loNew > -MAX_FINITE_FP32 && loNew < MAX_FINITE_FP32)) {
        loNew = 0.0f;
    }
    lo = loNew;
    hi = hNew;
}

// Load a VL of T from UB into a fp32 RegTensor, casting fp16 -> fp32 (fp32 passes through).
template <typename T>
__aicore__ inline void LoadAndCast(RegTensor<float>& dstReg, __local_mem__ T* srcAddr, MaskReg& maskReg,
                                   uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstReg, srcAddr + srcOffset);
    } else {
        RegTensor<T> dstRegB16;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(dstRegB16, srcAddr + srcOffset);
        Cast<float, T, castTraitB162B32>(dstReg, dstRegB16, maskReg);
    }
}

// Store a fp32 dx RegTensor to UB as T (fp32 passes through, fp16 casts + packs).
template <typename T>
__aicore__ inline void StoreDx(__local_mem__ T* dstAddr, uint32_t dstOffset, RegTensor<float>& dxReg, MaskReg& maskReg)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstAddr + dstOffset, dxReg, maskReg);
    } else {
        RegTensor<T> dxRegB16;
        Cast<T, float, castTraitB322B16>(dxRegB16, dxReg, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr + dstOffset, dxRegB16, maskReg);
    }
}

// 跨核 workspace 缓存可见性(写侧 clean, 读侧 clean+invalidate, 缺一不可):
// 读侧若只用 CACHELINE_OUT(只写回不失效), 本核 DCache 里的旧行仍有效, SyncAll 后
// 读邻核槽位会拿到自己的旧副本(跨核结果随机错一个切片)。本平台 auto_sync:false +
// --cce-no-dcache-flush, 无自动缓存维护兜底。
template <typename T>
__aicore__ inline void WsCacheFlush(AscendC::GlobalTensor<T>& ws)
{
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(ws[0]);
    PipeBarrier<PIPE_ALL>();
}

// 读侧: clean + invalidate, 确保随后的读命中 L2/GM 最新值
template <typename T>
__aicore__ inline void WsCacheInvalidate(AscendC::GlobalTensor<T>& ws)
{
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_ALL>(ws[0]);
    PipeBarrier<PIPE_ALL>();
}

// dx = (dy - y*s) / n 的补偿算式: 设备 vdiv 非正确舍入(约 1 ULP), n 的 fp32 舍入也会
// 乘到 dx 上, 朴素三步链在比值判据下没有余量。这里做三处补偿(算法语义不变):
//   1) num = fl(dy - y*s) 用融合乘加, 乘积与减法合并为一次舍入;
//   2) 商做残差修正 q + (num - q*n)/n, 得到正确舍入的商;
//   3) n 的舍入残差用 k 补掉, 即 dx = q*(1-k)(k 由 ComputeSqrtResidual 每块算一次)。
// 修正项对非有限的 q*n 置 0, 让 IEEE 语义原样传播。WITH_K=false 表示 n 本身精确(如 D==1)。
// s 以 (sHi, sLo) 两段传入, 避免先合成 fp32 丢掉补偿残差。
template <bool WITH_K = true>
__aicore__ inline void ComputeDxCompensated(RegTensor<float>& dxReg, RegTensor<float>& yReg, RegTensor<float>& dyReg,
                                            RegTensor<float>& sHiReg, RegTensor<float>& sLoReg, RegTensor<float>& nReg,
                                            RegTensor<float>& kReg, MaskReg& mask)
{
    RegTensor<float> numReg, qReg, corrReg, tReg, negReg, absReg;
    MaskReg finMask;
    Muls(numReg, dyReg, 1.0F, mask);         // num = dy
    Muls(negReg, yReg, -1.0F, mask);         // -y
    MulAddDst(numReg, negReg, sHiReg, mask); // num = fl(dy - y*sHi)  (乘积+减法一次舍入)
    Mul(tReg, yReg, sLoReg, mask);           // y*sLo
    Sub(numReg, numReg, tReg, mask);         // num = dy - y*(sHi+sLo)
    Div(qReg, numReg, nReg, mask);           // q ≈ num/n            (vdiv 约 1 ULP)
    // 只在 q*n 有限时做残差修正: 同时盖住 q 非有限(n=0)与 n 非有限(eps=inf, 0*inf=nan)。
    Mul(tReg, qReg, nReg, mask); // q*n
    Abs(absReg, tReg, mask);
    Compares<float, CMPMODE::LE>(finMask, absReg, MAX_FINITE_FP32, mask);
    Muls(negReg, qReg, -1.0F, finMask);       // -q   (非有限位为 0)
    MulAddDst(numReg, negReg, nReg, finMask); // num = num - q*n      (精确残差)
    Div(corrReg, numReg, nReg, finMask);      // r/n
    if constexpr (WITH_K) {
        Mul(tReg, qReg, kReg, finMask);       // q*k
        Sub(corrReg, corrReg, tReg, finMask); // corr = r/n - q*k
    }
    Add(dxReg, qReg, corrReg, mask); // dx = q + corr
}

// n = sqrt(sq) 的 fp32 舍入残差系数 k = (sq - n²)/(2n²), 使 n_true = n*(1+k)。
// 每行/每块算一次(各 lane 同值), 不进入逐元素循环。nReg 需已由 SQRT_PRECISE_MODE 求出。
// n 被 eps 夹住时(nullary: n == eps)平方和与 eps 无关, k 归零。
__aicore__ inline void ComputeSqrtResidual(RegTensor<float>& kReg, RegTensor<float>& nReg, RegTensor<float>& sqReg,
                                           float eps, MaskReg& mask)
{
    RegTensor<float> eReg, pReg, negReg, twoReg, zeroReg;
    MaskReg gtMask;
    Muls(eReg, sqReg, 1.0F, mask);                         // e = sq
    Muls(negReg, nReg, -1.0F, mask);                       // -n
    MulAddDst(eReg, negReg, nReg, mask);                   // e = sq - n²   (融合乘加 => 精确)
    Mul(pReg, nReg, nReg, mask);                           // n²
    Muls(twoReg, pReg, 2.0F, mask);                        // 2n²
    Div(kReg, eReg, twoReg, mask);                         // k = (sq - n²)/(2n²)
    Compares<float, CMPMODE::GT>(gtMask, nReg, eps, mask); // n > eps 才需要补偿
    Duplicate(zeroReg, 0.0F, mask);
    Select(kReg, kReg, zeroReg, gtMask);
}

} // namespace L2NormalizeGrad
#endif // L2_NORMALIZE_GRAD_REGBASE_COMMON_H
