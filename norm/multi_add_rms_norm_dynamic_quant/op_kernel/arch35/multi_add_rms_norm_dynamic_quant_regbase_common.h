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
 * \file multi_add_rms_norm_dynamic_quant_regbase_common.h
 * \brief
 */
#ifndef MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_COMMON_H_
#define MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_COMMON_H_

#include <cmath>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

namespace MultiAddRmsNormDynamicQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using RmsNorm::castTraitFp322Fp8;
using RmsNorm::castTraitFp322Hifp8;
using RmsNorm::CopyInX;
using RmsNorm::CopyOutX;
using RmsNorm::CopyOutY;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;
using RmsNorm::YCopyOutImpl;

constexpr uint64_t ALIGN_512_FACTOR = 512;
constexpr uint64_t ALIGN_32_FACTOR = 32;
constexpr uint64_t BLOCK_SIZE = 32;
constexpr uint64_t B32_BLOCK_NUM = 8;
constexpr uint64_t B8_BLOCK_NUM = 32;
constexpr int32_t CONST_FACTOR_2 = 2;
constexpr uint32_t SUM_COUNT = 2;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t NUM_ONE = 1;
constexpr uint8_t UNIT_64_BYTE_POW = 3;

// multi-add:从 x1 TensorList 的 GM_ADDR 取第 index 个张量地址(参照 ascend910b base kernel GetTensorAddr)
template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> UNIT_64_BYTE_POW);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}

constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / static_cast<int32_t>(sizeof(float)));
constexpr uint32_t NUM_TWO_DF = 2;  // 两段式(hi/lo)用
constexpr uint32_t NUM_FOUR_DF = 4; // 两段式累加缓冲: 每段留 2*V_LENGTH 地址空间(整 VL 载入余量)
constexpr float DIV_FACTOR_INT8 = (static_cast<float>(1.0) / 127);
constexpr float DIV_FACTOR_FP8E4M3FN = (static_cast<float>(1.0) / 448);
constexpr float DIV_FACTOR_FP8E5M2 = (static_cast<float>(1.0) / 57344);
constexpr float DIV_FACTOR_HIFP8 = (static_cast<float>(1.0) / 32768);

constexpr AscendC::Reg::CastTrait castTraitFp322Fp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp162Int8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

template <typename TilingData>
__aicore__ inline void InitTiling(uint64_t& numM, uint64_t& numN, uint64_t& baseM, uint64_t& baseN,
                                  uint64_t& baseNDtypeAlign, uint64_t& baseNReduceAlign, uint64_t& powerSplit,
                                  uint64_t& mPerCore, uint64_t& mLastCore, float& epsilon, float& avgFactor,
                                  const TilingData* tilingData)
{
    numM = tilingData->numM;
    numN = tilingData->numN;
    baseM = tilingData->baseM;
    baseN = tilingData->baseN;
    baseNDtypeAlign = tilingData->baseNDtypeAlign;
    baseNReduceAlign = tilingData->baseNReduceAlign;
    powerSplit = tilingData->powerSplit;
    mPerCore = tilingData->mPerCore;
    mLastCore = tilingData->mLastCore;
    epsilon = tilingData->epsilon;
    avgFactor = tilingData->avgFactor;
}

__aicore__ inline void CopyOutScale(GlobalTensor<float>& scaleGm, TQue<QuePosition::VECOUT, 1>& outQueueScale,
                                    uint64_t gmOffset, uint32_t blockLen)
{
    LocalTensor<float> scaleLocal = outQueueScale.DeQue<float>();
    RmsNorm::DataCopyImpl<float>(scaleGm[gmOffset], scaleLocal, 1, blockLen);
    outQueueScale.FreeTensor(scaleLocal);
}

template <typename T, typename Queue>
__aicore__ inline void CopyInParamToQueue(Queue& inQueue, GlobalTensor<T>& srcGm, uint64_t numN)
{
    LocalTensor<T> local = inQueue.template AllocTensor<T>();
    RmsNorm::DataCopyImpl<T>(local, srcGm, 1, numN);
    inQueue.EnQue(local);
}

template <typename T_SMOOTH_SCALE, typename SmoothScale1Queue, typename SmoothScale2Queue>
__aicore__ inline void CopyInDynamicQuantCommon(SmoothScale1Queue& inQueueSmoothScale1,
                                                SmoothScale2Queue& inQueueSmoothScale2,
                                                GlobalTensor<T_SMOOTH_SCALE>& smoothScale1Gm,
                                                GlobalTensor<T_SMOOTH_SCALE>& smoothScale2Gm, uint64_t numN,
                                                bool hasSmoothScale1, bool hasSmoothScale2)
{
    if (hasSmoothScale1) {
        CopyInParamToQueue(inQueueSmoothScale1, smoothScale1Gm, numN);
    }
    if (hasSmoothScale2) {
        CopyInParamToQueue(inQueueSmoothScale2, smoothScale2Gm, numN);
    }
}

template <typename T_X, typename T_SMOOTH_SCALE, typename SmoothScale1Queue, typename SmoothScale2Queue,
          typename BetaQueue>
__aicore__ inline void PrepareOptionalParamLocals(SmoothScale1Queue& inQueueSmoothScale1,
                                                  SmoothScale2Queue& inQueueSmoothScale2, BetaQueue& inQueueBeta,
                                                  GlobalTensor<T_X>& betaGm,
                                                  LocalTensor<T_SMOOTH_SCALE>& smoothScale1Local,
                                                  LocalTensor<T_SMOOTH_SCALE>& smoothScale2Local,
                                                  LocalTensor<T_X>& betaLocal, uint64_t numN, bool hasSmoothScale1,
                                                  bool hasSmoothScale2, bool hasBeta)
{
    if (hasSmoothScale1) {
        smoothScale1Local = inQueueSmoothScale1.template DeQue<T_SMOOTH_SCALE>();
    }
    if (hasSmoothScale2) {
        smoothScale2Local = inQueueSmoothScale2.template DeQue<T_SMOOTH_SCALE>();
    }
    if (hasBeta) {
        CopyInParamToQueue(inQueueBeta, betaGm, numN);
        betaLocal = inQueueBeta.template DeQue<T_X>();
    }
}

template <typename T_X, typename T_Y, typename T_SMOOTH_SCALE>
__aicore__ inline void InitOptionalGmBuffers(GlobalTensor<T_SMOOTH_SCALE>& smoothScale1Gm,
                                             GlobalTensor<T_SMOOTH_SCALE>& smoothScale2Gm, GlobalTensor<T_Y>& y2Gm,
                                             GlobalTensor<float>& scale2Gm, GlobalTensor<T_X>& betaGm,
                                             GM_ADDR smoothScale1, GM_ADDR smoothScale2, GM_ADDR y2, GM_ADDR scale2,
                                             GM_ADDR beta, uint64_t gmOffset, uint64_t gmLen, uint64_t scalesGmOffset,
                                             uint64_t mCore, uint64_t numN, bool hasSmoothScale1, bool hasSmoothScale2,
                                             bool hasY2Scale2, bool hasBeta)
{
    if (hasSmoothScale1) {
        smoothScale1Gm.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smoothScale1, numN);
    }
    if (hasSmoothScale2) {
        smoothScale2Gm.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smoothScale2, numN);
    }
    if (hasY2Scale2) {
        y2Gm.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset, gmLen);
        scale2Gm.SetGlobalBuffer((__gm__ float*)scale2 + scalesGmOffset, mCore);
    }
    if (hasBeta) {
        betaGm.SetGlobalBuffer((__gm__ T_X*)beta, numN);
    }
}

template <typename T_X, typename T_GAMMA, typename T_SMOOTH_SCALE = float, bool HAS_SMOOTH_SCALE = true,
          bool HAS_BETA = false, typename T_Y>
__aicore__ inline void ComputeYScale(LocalTensor<T_Y>& yLocal, LocalTensor<float>& scaleLocal, LocalTensor<T_X>& xLocal,
                                     LocalTensor<float>& rstdLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                     LocalTensor<T_GAMMA>& betaLocal, LocalTensor<T_SMOOTH_SCALE>& smoothScaleLocal,
                                     LocalTensor<float>& yTmpLocal, uint32_t rstdScaleOffset, uint32_t calCount)
{
    uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);

    __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
    __local_mem__ T_SMOOTH_SCALE* smoothScaleAddr;
    if constexpr (HAS_SMOOTH_SCALE) {
        smoothScaleAddr = (__ubuf__ T_SMOOTH_SCALE*)smoothScaleLocal.GetPhyAddr();
    }
    __local_mem__ T_GAMMA* betaAddr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T_GAMMA*)betaLocal.GetPhyAddr();
    }
    __local_mem__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();
    __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        // VF0. Calc scale
        RegTensor<float> rstdReg, scaleReg;
        RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
        MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg maskReg;

        Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
        DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
            maskReg = UpdateMask<float>(calCount);
            NormCommon::LoadCastRegVF(xRegFp32, xAddr, idx, maskReg);
            NormCommon::LoadCastRegVF(gammaRegFp32, gammaAddr, idx, maskReg);
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVF(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
            }
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVF(betaRegFp32, betaAddr, idx, maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
            Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
            if constexpr (HAS_BETA) {
                Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                DataCopy<float>(yTmpAddr + idx * V_LENGTH, yRegFp32, maskReg);
                Abs(yRegFp32, yRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            } else {
                DataCopy<float>(yTmpAddr + idx * V_LENGTH, xRegFp32, maskReg);
                Abs(yRegFp32, xRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            }
        }
        ReduceMax(scaleReg, scaleReg, maskRegFull);
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
    }
    PipeBarrier<PIPE_V>();

    uint16_t repeatTimes2 = (uint16_t)CeilDivision(calCount, V_LENGTH);
    __VEC_SCOPE__
    {
        // VF1. Calc y
        RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;

        DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes2; idx++) {
            maskReg = UpdateMask<float>(calCount);
            DataCopy<float>(yRegFp32, yTmpAddr + idx * V_LENGTH);
            Div(yRegFp32, yRegFp32, scaleReg, maskReg);
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
            }
            DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        }
    }
}

template <typename T_X, typename T_GAMMA, typename T_SMOOTH_SCALE = float, bool HAS_SMOOTH_SCALE = true,
          bool HAS_BETA = false, typename T_Y>
__aicore__ inline void ComputeReduceMax(LocalTensor<float>& scaleLocal, LocalTensor<float>& yTmpLocal,
                                        LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal,
                                        LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal,
                                        LocalTensor<T_SMOOTH_SCALE>& smoothScaleLocal, uint32_t rstdScaleOffset,
                                        uint32_t calCount)
{
    uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);

    __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
    __local_mem__ T_GAMMA* betaAddr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T_GAMMA*)betaLocal.GetPhyAddr();
    }
    __local_mem__ T_SMOOTH_SCALE* smoothScaleAddr;
    if constexpr (HAS_SMOOTH_SCALE) {
        smoothScaleAddr = (__ubuf__ T_SMOOTH_SCALE*)smoothScaleLocal.GetPhyAddr();
    }
    __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> rstdReg, scaleReg, scaleLastReg;
        RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
        MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg maskReg;

        Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
        DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
        DataCopy<float>(scaleLastReg, scaleAddr + rstdScaleOffset);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
            maskReg = UpdateMask<float>(calCount);
            NormCommon::LoadCastRegVF(xRegFp32, xAddr, idx, maskReg);
            NormCommon::LoadCastRegVF(gammaRegFp32, gammaAddr, idx, maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVF(betaRegFp32, betaAddr, idx, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVF(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
            Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
            if constexpr (HAS_BETA) {
                Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                // 量化是尺度不变运算:smooth_scale 的量级在 inp1 与 scale 中完全约掉。
                // 若把 inp1 = y*smooth_scale 物化进 UB,smooth_scale 极小时(如 FLT_MIN 量级)
                // inp1 与 scale 会掉进 fp32 次正规区,被矢量单元的 FTZ/DAZ 抹成 0 -> 输出整体饱和。
                // 故此处只存归一化后的 y,量级信息留在 row_max 里,由 ComputeY 以
                // k=(smooth_scale*quantMax)/row_max 合成。
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                DataCopy<float>(yTmpAddr + idx * V_LENGTH, xRegFp32, maskReg); // 存 y 而非 y*smooth
                Abs(yRegFp32, yRegFp32, maskReg);                              // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull);                // row_max = max|y*smooth|
            } else {
                DataCopy<float>(yTmpAddr + idx * V_LENGTH, xRegFp32, maskReg);
                Abs(yRegFp32, xRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            }
        }
        ReduceMax(scaleReg, scaleReg, maskRegFull);
        Max(scaleReg, scaleReg, scaleLastReg, maskRegOne);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
    }
}

// ======================= 两段式(double-float)基元 =======================
// scale = row_max/quantMax 是逐行的单值输出, 它的误差不会被后续运算平均掉。
// row_max 来自 Sigma x^2 -> rstd -> q=x*rstd*gamma*smooth 这条链, 每级一次 fp32 舍入,
// 累积后 scale 可偏离正确舍入(>0.5 ULP)。这一类误差只能整链补偿: 任一级留在单段 fp32,
// 其残差都会被后级乘回每个元素, 因此 Sigma x^2 / rstd / row_max 三级统一用两段式(hi+lo)。
// 基元只用加/减/乘与单次舍入 FMA(FusedMulDstAdd) 表达, 不依赖 fp64。
// 注意: MulAddDst 不保证单次舍入, 不能用来取残差。

// TwoProd: p = fl(a*b), e = a*b - p(精确)。依赖 FMA 单次舍入。
__simd_callee__ inline void DfTwoProd(RegTensor<float>& p, RegTensor<float>& e, RegTensor<float>& a,
                                      RegTensor<float>& b, MaskReg& mask)
{
    RegTensor<float> negP;
    Mul(p, a, b, mask);
    Muls(negP, p, static_cast<float>(-1.0), mask);
    Muls(e, a, static_cast<float>(1.0), mask); // e = a(拷贝, 乘 1 精确)
    FusedMulDstAdd(e, b, negP, mask);          // e = a*b - p
}

// TwoSum(Knuth): s = fl(a+b), e = (a+b) - s(精确), 不要求 |a|>=|b|。
__simd_callee__ inline void DfTwoSum(RegTensor<float>& s, RegTensor<float>& e, RegTensor<float>& a, RegTensor<float>& b,
                                     MaskReg& mask)
{
    RegTensor<float> bb, aa, da, db;
    Add(s, a, b, mask);
    Sub(bb, s, a, mask);
    Sub(aa, s, bb, mask);
    Sub(da, a, aa, mask);
    Sub(db, b, bb, mask);
    Add(e, da, db, mask);
}

// 两段式取最大的合并步(输入已是非负的 |q|): 字典序 hi 优先, hi 相等再比 lo
__simd_callee__ inline void DfMaxMerge(RegTensor<float>& aHi, RegTensor<float>& aLo, RegTensor<float>& bHi,
                                       RegTensor<float>& bLo, MaskReg& mask)
{
    MaskReg gtHi, eqHi, gtLo, both, upd;
    Compare<float, CMPMODE::GT>(gtHi, bHi, aHi, mask);
    Compare<float, CMPMODE::EQ>(eqHi, bHi, aHi, mask);
    Compare<float, CMPMODE::GT>(gtLo, bLo, aLo, mask);
    And(both, eqHi, gtLo, mask);
    Or(upd, gtHi, both, mask);
    Select(aHi, bHi, aHi, upd);
    Select(aLo, bLo, aLo, upd);
}

// 逐 slice 更新两段式 row_max(per-lane 累加器放 accAddr: hi[0,2V) lo[2V,4V)), 并落盘 y。
// q = x*rstd*gamma*smooth 全程两段式: w=gamma*smooth 在 fp32 下精确(b16 输入, 积 <=22 位),
// 故只需两次 TwoProd。y 输出仍是原式 (x*rstd_hi)*gamma。
template <typename T_GAMMA, typename T_SMOOTH_SCALE>
__aicore__ inline void ReduceMaxDfSlice(__local_mem__ float* accAddr, LocalTensor<float>& yTmpLocal,
                                        LocalTensor<float>& xLocal, LocalTensor<float>& rstdLocal,
                                        LocalTensor<float>& rstdLoLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                        LocalTensor<T_SMOOTH_SCALE>& smoothScaleLocal, uint32_t rstdScaleOffset,
                                        uint32_t calCount)
{
    uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, (uint32_t)V_LENGTH);
    uint32_t sreg = calCount;
    __local_mem__ float* xAddr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ float* rstdLoAddr = (__ubuf__ float*)rstdLoLocal.GetPhyAddr();
    __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
    __local_mem__ T_SMOOTH_SCALE* smoothAddr = (__ubuf__ T_SMOOTH_SCALE*)smoothScaleLocal.GetPhyAddr();
    __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> mHi, mLo, rHi, rLo, xReg, gReg, sReg, wReg, xrHi, xrLo, qHi, qLo, tmp, yReg;
        MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskReg;
        DataCopy<float>(mHi, accAddr);
        DataCopy<float>(mLo, accAddr + NUM_TWO_DF * V_LENGTH);
        DataCopy<float, LoadDist::DIST_BRC_B32>(rHi, rstdAddr + rstdScaleOffset);
        DataCopy<float, LoadDist::DIST_BRC_B32>(rLo, rstdLoAddr + rstdScaleOffset);
        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sreg);
            DataCopy<float>(xReg, xAddr + idx * V_LENGTH);
            NormCommon::LoadCastRegVF(gReg, gammaAddr, idx, maskReg);
            NormCommon::LoadCastRegVF(sReg, smoothAddr, idx, maskReg);
            DfTwoProd(xrHi, xrLo, xReg, rHi, maskReg); // x*rstd_hi
            Mul(tmp, xReg, rLo, maskReg);
            Add(xrLo, xrLo, tmp, maskReg);  // + x*rstd_lo
            Mul(wReg, gReg, sReg, maskReg); // w = gamma*smooth(精确)
            DfTwoProd(qHi, qLo, xrHi, wReg, maskReg);
            Mul(tmp, xrLo, wReg, maskReg);
            Add(qLo, qLo, tmp, maskReg);    // q = qHi + qLo
            Mul(yReg, xrHi, gReg, maskReg); // y = (x*rstd_hi)*gamma(原式)
            DataCopy<float>(yTmpAddr + idx * V_LENGTH, yReg, maskReg);
            // |q| 两段同时取反后按字典序取最大
            MaskReg isNeg;
            RegTensor<float> zero, nHi, nLo, aHi, aLo;
            Duplicate(zero, static_cast<float>(0.0), maskReg);
            Compare<float, CMPMODE::LT>(isNeg, qHi, zero, maskReg);
            Muls(nHi, qHi, static_cast<float>(-1.0), maskReg);
            Muls(nLo, qLo, static_cast<float>(-1.0), maskReg);
            Select(aHi, nHi, qHi, isNeg);
            Select(aLo, nLo, qLo, isNeg);
            DfMaxMerge(mHi, mLo, aHi, aLo, maskReg);
        }
        DataCopy<float>(accAddr, mHi, maskFull);
        DataCopy<float>(accAddr + NUM_TWO_DF * V_LENGTH, mLo, maskFull);
    }
}

// 横向把 V_LENGTH 条 lane 的两段式最大值收成 1 个, 写回 scaleLocal[offset](hi)/scaleLoLocal[offset](lo)。
// 对齐纪律同 Σx²: 成对只到 stride=8(整 VL 载入须 32B 对齐), 末 8 个用广播载入。
__aicore__ inline void FinalizeMaxDf(__local_mem__ float* accAddr, LocalTensor<float>& scaleLocal,
                                     LocalTensor<float>& scaleLoLocal, uint32_t offset)
{
    for (uint32_t stride = V_LENGTH / NUM_TWO_DF; stride >= B32_BLOCK_NUM; stride >>= 1) {
        uint32_t cnt = stride;
        __VEC_SCOPE__
        {
            RegTensor<float> aHi, aLo, bHi, bLo;
            MaskReg m = UpdateMask<float>(cnt);
            DataCopy<float>(aHi, accAddr);
            DataCopy<float>(bHi, accAddr + stride);
            DataCopy<float>(aLo, accAddr + NUM_TWO_DF * V_LENGTH);
            DataCopy<float>(bLo, accAddr + NUM_TWO_DF * V_LENGTH + stride);
            DfMaxMerge(aHi, aLo, bHi, bLo, m);
            DataCopy<float>(accAddr, aHi, m);
            DataCopy<float>(accAddr + NUM_TWO_DF * V_LENGTH, aLo, m);
        }
    }
    __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __local_mem__ float* sLoAddr = (__ubuf__ float*)scaleLoLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> mHi, mLo, aHi, aLo;
        MaskReg m1 = CreateMask<float, MaskPattern::VL1>();
        DataCopy<float, LoadDist::DIST_BRC_B32>(mHi, accAddr);
        DataCopy<float, LoadDist::DIST_BRC_B32>(mLo, accAddr + NUM_TWO_DF * V_LENGTH);
        for (uint16_t k = 1; k < (uint16_t)B32_BLOCK_NUM; k++) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(aHi, accAddr + k);
            DataCopy<float, LoadDist::DIST_BRC_B32>(aLo, accAddr + NUM_TWO_DF * V_LENGTH + k);
            DfMaxMerge(mHi, mLo, aHi, aLo, m1);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + offset, mHi, m1);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sLoAddr + offset, mLo, m1);
    }
}

// scale = (row_max_hi + row_max_lo)/quantMax, 只在最后落一次舍入:
//   s0 = fl(hi/qmax); r = hi - s0*qmax(FMA 精确); s = s0 + (r + lo)/qmax
template <typename T_Y>
__aicore__ inline void ComputeScaleDf(LocalTensor<float>& scaleLocal, LocalTensor<float>& scaleLoLocal, uint32_t offset)
{
    __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __local_mem__ float* sLoAddr = (__ubuf__ float*)scaleLoLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> hi, lo, qmaxReg, s0, negS0, r, corr, tmp;
        MaskReg m1 = CreateMask<float, MaskPattern::VL1>();
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        DataCopy<float, LoadDist::DIST_BRC_B32>(hi, sAddr + offset);
        DataCopy<float, LoadDist::DIST_BRC_B32>(lo, sLoAddr + offset);
        Duplicate(qmaxReg, quantMaxV, m1);
        Div(s0, hi, qmaxReg, m1); // s0 = fl(hi/qmax)
        Muls(negS0, s0, static_cast<float>(-1.0), m1);
        Muls(r, negS0, static_cast<float>(1.0), m1); // r = -s0
        FusedMulDstAdd(r, qmaxReg, hi, m1);          // r = hi - s0*qmax(单次舍入 => 精确余)
        Add(corr, r, lo, m1);
        Div(tmp, corr, qmaxReg, m1);
        Add(s0, s0, tmp, m1); // 最后一次舍入
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + offset, s0, m1);
    }
}

template <typename T_Y>
__aicore__ inline void ComputeScale(LocalTensor<float>& scaleLocal, uint32_t rstdScaleOffset)
{
    __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> scaleReg;
        MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();

        DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset);
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
    }
}

// xLocal 存归一化后的 y(由 ComputeReduceMax 落盘),scaleLocal[offset] 存 row_max(非 scale)。
// smoothScaleAddr 非空时按 k=(smooth_scale*quantMax)/row_max 合成,否则 y/row_max*quantMax。
// 调用方须在本函数之后再调 ComputeScale 把 row_max 换算成真实 scale。
template <typename T_Y, typename T_SMOOTH_SCALE = float>
__aicore__ inline void ComputeY(LocalTensor<T_Y>& yLocal, LocalTensor<float>& scaleLocal, LocalTensor<float>& xLocal,
                                uint32_t rstdScaleOffset, uint32_t calCount,
                                __local_mem__ T_SMOOTH_SCALE* smoothScaleAddr = nullptr)
{
    uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);

    __local_mem__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();
    __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __local_mem__ float* xAddr = (__ubuf__ float*)xLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg, ssRegFp32, kReg;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;
        MaskReg maskRegAll = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> preReg, invReg, rmScaled, denReg, bigReg, oneReg, qmaxReg;

        // SUBNORM_GUARD 以下用 PRE_SCALE(2 的幂, 精确)把分子分母同时搬正:
        //   inv = qmax/(row_max*PRE),  k = (ss*PRE)*inv —— 2^p 精确约掉, 两侧均为正规数。
        // 修的是「row_max 自身落 fp32 次正规区 -> Div 分母被 DAZ 当 0 -> 商 inf -> 输出整体饱和」;
        // 同时把 per-element 的 Div 降为 per-row 一次。
        constexpr float SUBNORM_GUARD = 1.0e-30f;
        constexpr float PRE_SCALE = 1208925819614629174706176.0f; // 2^80
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset); // row_max
        Duplicate(bigReg, PRE_SCALE, maskRegAll);
        Duplicate(oneReg, static_cast<float>(1.0), maskRegAll);
        Duplicate(qmaxReg, quantMaxV, maskRegAll);
        MaskReg isSmall;
        CompareScalar<float, CMPMODE::LT>(isSmall, scaleReg, SUBNORM_GUARD, maskRegAll);
        Select(preReg, bigReg, oneReg, isSmall);
        Mul(rmScaled, scaleReg, preReg, maskRegAll);
        MaskReg isZero;
        CompareScalar<float, CMPMODE::EQ>(isZero, rmScaled, static_cast<float>(0.0), maskRegAll);
        Select(denReg, oneReg, rmScaled, isZero); // 零行: 分母换 1 -> inv=qmax -> y1=0, 规避 0/0
        Div(invReg, qmaxReg, denReg, maskRegAll);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
            maskReg = UpdateMask<float>(calCount);
            DataCopy<float>(yRegFp32, xAddr + idx * V_LENGTH);
            if (smoothScaleAddr != nullptr) {
                // k = (ss*PRE)*inv —— 全程正规, 无 per-element Div
                NormCommon::LoadCastRegVF(ssRegFp32, smoothScaleAddr, idx, maskReg);
                Mul(ssRegFp32, ssRegFp32, preReg, maskReg);
                Mul(kReg, ssRegFp32, invReg, maskReg);
                Mul(yRegFp32, yRegFp32, kReg, maskReg);
            } else {
                // 无 smooth_scale: 量级在 y 上, 故把 PRE 施加在 y 侧
                Mul(yRegFp32, yRegFp32, preReg, maskReg);
                Mul(yRegFp32, yRegFp32, invReg, maskReg);
            }
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
            }
            DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        }
    }
}

// 增量输出:y = xOut * rstd * gamma(RmsNorm 结果,量化前),cast 回 T_X 写出。
// xLocal 为 fp32 的 xOut(=Σx1+x2),rstdLocal[rstdOffset] 为该行 rstd。
template <typename T_X, typename T_GAMMA>
__aicore__ inline void ComputeYOut(LocalTensor<T_X>& yLocal, LocalTensor<float>& xLocal, LocalTensor<float>& rstdLocal,
                                   LocalTensor<T_GAMMA>& gammaLocal, uint32_t rstdOffset, uint32_t calCount)
{
    uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);

    __local_mem__ float* xAddr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
    __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> rstdReg, xRegFp32, gammaRegFp32;
        MaskReg maskReg;

        DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
            maskReg = UpdateMask<float>(calCount);
            DataCopy<float>(xRegFp32, xAddr + idx * V_LENGTH);
            NormCommon::LoadCastRegVF(gammaRegFp32, gammaAddr, idx, maskReg);
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
            Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
            StoreRegForDtype<T_X>(yAddr, xRegFp32, maskReg, idx * V_LENGTH);
        }
    }
}

} // namespace MultiAddRmsNormDynamicQuant
#endif // _MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_COMMON_H_
