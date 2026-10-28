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
 * \file add_layer_norm_vf.h
 * \brief AddLayerNorm 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的 __simd_callee__ 辅助函数。
 *
 *
 * 本头文件依赖 add_layer_norm_regbase_common.h 先行引入的 NormCommon 符号
 * （reduce_common_regbase.h），只能从 add_layer_norm_regbase_common.h 包含，不可单独包含
 * （与 norm_common/op_kernel/reduce_common_regbase_vf.h 的包含约定一致）。
 */

#ifndef ADD_LAYER_NORM_VF_H
#define ADD_LAYER_NORM_VF_H

#include "kernel_operator.h"

// tiling-key bias mode macros (moved from add_layer_norm_regbase_common.h; expanded wherever a
// TILING_KEY template parameter is in scope)
#define IS_BIAS_ELEWISE ((TILING_KEY % 10) == 1)
#define IS_BIAS_BROADCAST ((TILING_KEY % 10) == 2)
#define IS_BIAS_NONE ((TILING_KEY % 10) == 0)

namespace AddLayerNorm {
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

constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr int32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数
// - LoadInputsToRegWithBias / LoadInputsToRegWithBiasNone / LoadInputsToReg：自
//   add_layer_norm_regbase_common.h 迁入（普查确认全部调用点均位于 VF 体内，范围外算子
//   仅使用各自的本地变体），直接改标记。
// - LoadGammaBetaCallee / StoreRegToOutputCallee：common.h 中的 __aicore__ 原版
//   （LoadGammaBeta / StoreRegToOutput）被范围外算子（quantize_add_layer_norm）在
//   __aicore__ 上下文调用而保留不动，此处为 VF 体内调用建 __simd_callee__ 变体，
//   逻辑完全一致。
// ---------------------------------------------------------------------------

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBias(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                    __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                                    uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr + offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr + offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }

    if constexpr (IsSameType<BIAS_TYPE, float>::value) {
        LoadAlign(biasFp32, (__ubuf__ BIAS_TYPE*)biasAddr + offset2);
    } else {
        RegTensor<BIAS_TYPE> bias;
        LoadAlign<BIAS_TYPE, LoadDist::DIST_UNPACK_B16>(bias, (__ubuf__ BIAS_TYPE*)biasAddr + offset2);
        Cast<float, BIAS_TYPE, castTraitB162B32>(biasFp32, bias, preg);
    }
    Add<float>(dst, x2Fp32, biasFp32, preg);

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr + offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr + offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }
    Add<float>(dst, dst, x1Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasNone(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                        RegTensor<float>& dst, MaskReg& preg, uint32_t offset0,
                                                        uint32_t offset1)
{
    RegTensor<float> x1Fp32, x2Fp32;

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr + offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr + offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr + offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr + offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }
    Add<float>(dst, x1Fp32, x2Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToReg(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                            __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                            uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    if constexpr (IS_BIAS_NONE) {
        LoadInputsToRegWithBiasNone(x1Addr, x2Addr, dst, preg, offset0, offset1);
    } else {
        LoadInputsToRegWithBias(x1Addr, x2Addr, biasAddr, dst, preg, offset0, offset1, offset2);
    }
}

template <typename T>
__simd_callee__ inline void LoadGammaBetaCallee(__ubuf__ T* gammaAddr, __ubuf__ T* betaAddr, RegTensor<float>& gamma,
                                                RegTensor<float>& beta, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> gammaFp16;
        RegTensor<half> betaFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(gammaFp16, (__ubuf__ half*)gammaAddr + offset);
        Cast<float, half, castTraitB162B32>(gamma, gammaFp16, preg);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(betaFp16, (__ubuf__ half*)betaAddr + offset);
        Cast<float, half, castTraitB162B32>(beta, betaFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> gammaBf16;
        RegTensor<bfloat16_t> betaBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gammaBf16, (__ubuf__ bfloat16_t*)gammaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(gamma, gammaBf16, preg);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(betaBf16, (__ubuf__ bfloat16_t*)betaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(beta, betaBf16, preg);
    } else {
        LoadAlign(gamma, (__ubuf__ float*)gammaAddr + offset);
        LoadAlign(beta, (__ubuf__ float*)betaAddr + offset);
    }
}

template <typename T>
__simd_callee__ inline void StoreRegToOutputCallee(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& preg,
                                                   uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> dst;
        Cast<half, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dstAddr + offset, dst, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> dst;
        Cast<bfloat16_t, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)dstAddr + offset, dst, preg);
    } else {
        StoreAlign((__ubuf__ float*)dstAddr + offset, src, preg);
    }
}

// __simd_callee__ 变体 of add_layer_norm_regbase_common.h 的 CEIL_DIV（__aicore__ 原版保留给宿主代码）
__simd_callee__ inline int32_t CeilDivCallee(int32_t x, int32_t y) { return (y > 0) ? (x + y - 1) / y : 0; }

// __simd_callee__ 变体 of NormCommon::DichotomyAdd（norm_common 共享文件内的 __aicore__ 原版，
// 被本仓多个算子的非 VF 上下文共用，不动；此处按模式 B 为 VF 体内调用建本仓变体，逻辑完全一致）
__simd_callee__ inline void DichotomyAddCallee(RegTensor<float>& dstReg, __local_mem__ float* src, uint16_t outerLoop,
                                               uint16_t innerLoop, uint32_t lastNum)
{
    RegTensor<float> tmpReg1;
    RegTensor<float> tmpReg2;
    RegTensor<float> tmpReg3;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t k = 0; k < outerLoop; k++) {
        innerLoop = innerLoop / NormCommon::DICHOTOMY_ADD_COEFF;
        for (uint16_t i = 0; i < innerLoop; i++) {
            DataCopy(tmpReg1, src + i * NormCommon::V_LENGTH);
            DataCopy(tmpReg2, src + (i + innerLoop) * NormCommon::V_LENGTH);
            Add(tmpReg3, tmpReg1, tmpReg2, pregMain);
            DataCopy(src + i * NormCommon::V_LENGTH, tmpReg3, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    uint32_t sreg0 = lastNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    DataCopy(tmpReg3, src);
    ReduceSum(dstReg, tmpReg3, pregLoop);
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

// ======================= add_layer_norm_regbase_common.h =======================

template <bool INIT, typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_vf__ inline void VFWelfordParallelUpdateCommonVF(__ubuf__ X1_TYPE* x1Local, __ubuf__ X2_TYPE* x2Local,
                                                        __ubuf__ BIAS_TYPE* biasLocal, __ubuf__ BIAS_TYPE* xOutLocal,
                                                        __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                        uint64_t calLen, uint16_t loopCount, float scale)
{
    RegTensor<float> x1;
    RegTensor<float> tmpMean;
    RegTensor<float> tmpVar;
    RegTensor<float> delta1;
    RegTensor<float> delta2;
    RegTensor<float> delat4;
    RegTensor<float> delta3;
    MaskReg pregLoop;
    uint32_t sreg0 = calLen;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
            x1Local, x2Local, biasLocal, x1, pregLoop, static_cast<uint32_t>(i * VL_FP32),
            static_cast<uint32_t>(i * VL_FP32), static_cast<uint32_t>(i * VL_FP32));
        StoreRegToOutputCallee(xOutLocal, x1, pregLoop, static_cast<uint32_t>(i * VL_FP32));
        if constexpr (INIT) {
            Duplicate(tmpMean, 0.0, pregLoop);
        } else {
            LoadAlign(tmpMean, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        }
        Sub(delta1, x1, tmpMean, pregLoop);
        Muls(delta2, delta1, scale, pregLoop);
        Add(tmpMean, tmpMean, delta2, pregLoop);
        StoreAlign(tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32), tmpMean, pregLoop);

        if constexpr (INIT) {
            Duplicate(tmpVar, 0.0, pregLoop);
        } else {
            LoadAlign(tmpVar, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        }
        Sub(delta3, x1, tmpMean, pregLoop);
        Mul(delat4, delta1, delta3, pregLoop);
        Add(tmpVar, tmpVar, delat4, pregLoop);
        StoreAlign(tmpVarLocal + static_cast<uint32_t>(i * VL_FP32), tmpVar, pregLoop);
    }
}

__simd_vf__ inline void VFWelfordParallelFinalizeNonAlignSituation1VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount, uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
    uint32_t dichotomyAddLastNum, uint32_t offset, uint32_t tailSize, float reduceScale, float reduceScaleCorrection,
    float cnt, float eps)
{
    float tailCnt = cnt + float(1.0);
    float coeff = tailCnt / cnt;
    float tailCountScale = tailCnt * reduceScale;
    float countScale = cnt * reduceScale;

    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint16_t dichotomyAddReminderRealLoopCount = CeilDivCallee(dichotomyAddReminder, VL_FP32);
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

    uint32_t welfordDiff = tailSize - dichotomyAddPower;
    uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
    uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
    uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
    uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;

    uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32 -
                                              welfordDiffReminderAlign;
    uint16_t dichotomyAddReminderLoopCount = CeilDivCallee(dichotomyAddReminderAfterSplit, VL_FP32);
    RegTensor<float> dichotomyAddMeanL;
    RegTensor<float> dichotomyAddMeanR;
    RegTensor<float> dichotomyAddVarL;
    RegTensor<float> dichotomyAddVarR;
    RegTensor<float> sumMean;
    RegTensor<float> mean;
    RegTensor<float> sumVar;
    RegTensor<float> var;
    RegTensor<float> deltaL;
    RegTensor<float> deltaR;
    RegTensor<float> one;
    RegTensor<float> rstd;
    RegTensor<float> tmp;

    MaskReg pregLoop;
    MaskReg pregLoop1;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;

    // 整块使用tailCountScale,尾块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, tailCountScale, pregMain);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // 处理welford第一次非对齐点, 整块使用tailCountScale,尾块部分使用tailCountScale, 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    uint32_t sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmp, dichotomyAddMeanR, coeff, pregLoop1);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanR, tmp, pregLoop1);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount,
                                                                           mean, pregMerge);
    }

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, mean, pregMerge);
    }
    // PART2: 整块剩余部分vcadd回刷UB,使用tailCountScale
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i, mean, pregMerge);
    }
    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(mean, mean, reduceScaleCorrection, pregMerge);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, tailCnt, pregMain);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregMain);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        Muls(tmp, deltaR, coeff, pregLoop1);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaR, tmp, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount,
                                                                           var, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);
        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, var, pregMerge);
    }
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i, var, pregMerge);
    }
    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScaleCorrection, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

__simd_vf__ inline void VFWelfordParallelFinalizeNonAlignSituation2VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount, uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
    uint32_t dichotomyAddLastNum, uint32_t offset, uint32_t tailSize, float reduceScale, float reduceScaleCorrection,
    float cnt, float eps)
{
    float countScale = cnt * reduceScale;
    float tailCnt = cnt + float(1.0);
    float tailCountScale = tailCnt * reduceScale;
    float coeff = tailCnt / cnt;

    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint16_t welfordDiffLoopCount = tailSize / VL_FP32;
    uint32_t welfordDiffReminder = tailSize - welfordDiffLoopCount * VL_FP32;
    uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
    uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;

    uint16_t dichotomyAddReminderRealLoopCount = CeilDivCallee(dichotomyAddReminder, VL_FP32);
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

    uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32 -
                                              welfordDiffReminderAlign;
    uint16_t dichotomyAddReminderLoopCount = CeilDivCallee(dichotomyAddReminderAfterSplit, VL_FP32);
    RegTensor<float> dichotomyAddMeanL;
    RegTensor<float> dichotomyAddMeanR;
    RegTensor<float> dichotomyAddVarL;
    RegTensor<float> dichotomyAddVarR;
    RegTensor<float> sumMeanReg;
    RegTensor<float> meanReg;
    RegTensor<float> sumVarReg;
    RegTensor<float> varReg;
    RegTensor<float> deltaL;
    RegTensor<float> deltaR;
    RegTensor<float> oneReg;
    RegTensor<float> rstdReg;
    RegTensor<float> tmpReg;

    MaskReg pregLoop;
    MaskReg pregLoop1;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;
    uint32_t sreg1;

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregMain);
        Add(sumMeanReg, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, sumMeanReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, meanReg, pregMerge);
    }

    // 处理welford第一次非对齐点, 尾块使用countScale,整块部分使用tailCountScale, 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmpReg, dichotomyAddMeanL, coeff, pregLoop1);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanL, tmpReg, pregLoop1);
        Add(sumMeanReg, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, sumMeanReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount,
                                                                           meanReg, pregMerge);
    }

    // 整块使用countScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMeanReg, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, sumMeanReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, meanReg, pregMerge);
    }
    // PART2: 整块剩余部分vcadd回刷UB,使用countScale
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i, meanReg, pregMerge);
    }
    DichotomyAddCallee(meanReg, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(meanReg, meanReg, reduceScaleCorrection, pregMerge);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, meanReg, pregMerge);

    // 计算rstd
    Duplicate(oneReg, float(1.0), pregMain);
    Duplicate(meanReg, meanReg, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, meanReg, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, cnt, pregMain);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregMain);

        Add(sumVarReg, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, sumVarReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, varReg, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, meanReg, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        Muls(tmpReg, deltaL, coeff, pregLoop1);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaL, tmpReg, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVarReg, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, sumVarReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount,
                                                                           varReg, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        MaskReg pregMask = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, meanReg, pregMask);
        Mul(deltaR, deltaR, deltaR, pregMask);
        Muls(deltaR, deltaR, cnt, pregMask);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMask);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregMask);
        Add(sumVarReg, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, sumVarReg, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, varReg, pregMerge);
    }

    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         ++i) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i, varReg, pregMerge);
    }
    DichotomyAddCallee(varReg, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(varReg, varReg, reduceScaleCorrection, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(varReg, rstdReg, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstdReg, pregMerge);
}

__simd_vf__ inline void VFWelfordParallelFinalizeNonAlignSituation3VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount, uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
    uint32_t dichotomyAddLastNum, uint32_t offset, uint32_t tailSize, float reduceScale, float reduceScaleCorrection,
    float cnt, float eps)
{
    float tailCnt = cnt + float(1.0);
    float countScale = cnt * reduceScale;
    float tailCountScale = tailCnt * reduceScale;
    float coeff = tailCnt / cnt;

    // 二分累加
    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint16_t dichotomyAddReminderLoopCount = CeilDivCallee(dichotomyAddReminder, VL_FP32);
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
    uint32_t dichotomyAddReminderRoundUp = dichotomyAddReminderLoopCount * VL_FP32;

    uint32_t welfordDiff = tailSize - dichotomyAddReminderRoundUp;
    uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
    uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
    uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
    uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;
    uint16_t dichotomyAddPowerRemainLoopCount = dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount -
                                                welfordDiffLoopCount - welfordReminderLoopCount;
    uint32_t dichotomyAddPowerOffset = dichotomyAddReminderRoundUp + welfordDiffLoopCount * VL_FP32 +
                                       welfordDiffReminderAlign;

    RegTensor<float> dichotomyAddMeanL;
    RegTensor<float> dichotomyAddMeanR;
    RegTensor<float> dichotomyAddVarL;
    RegTensor<float> dichotomyAddVarR;
    RegTensor<float> sumMean;
    RegTensor<float> meanReg;
    RegTensor<float> sumVar;
    RegTensor<float> varReg;
    RegTensor<float> deltaL;
    RegTensor<float> deltaR;
    RegTensor<float> one;
    RegTensor<float> rstd;
    RegTensor<float> tmp;

    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0 = dichotomyAddReminder;
    // 整块使用tailCountScale, 尾块使用CountScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, meanReg, pregMerge);
    }

    // 剩余整块需要拆分成多部分
    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + i, meanReg, pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(tmp, dichotomyAddMeanL, coeff, pregLoop);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + i, meanReg, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(meanReg, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + welfordReminderLoopCount + i,
            meanReg, pregMerge);
    }

    DichotomyAddCallee(meanReg, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(meanReg, meanReg, reduceScaleCorrection, pregMerge);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, meanReg, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate(meanReg, meanReg, pregMain);
    // 整块使用tailCountScale, 尾块使用CountScale
    sreg0 = dichotomyAddReminder;
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);

        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, meanReg, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, varReg, pregMerge);
    }

    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + i, varReg, pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        Muls(tmp, deltaL, coeff, pregLoop);
        Copy<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaL, tmp, pregLoop);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + i, varReg, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Sub(deltaL, dichotomyAddMeanL, meanReg, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + welfordReminderLoopCount + i,
            varReg, pregMerge);
    }

    DichotomyAddCallee(varReg, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(varReg, varReg, reduceScaleCorrection, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(varReg, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

// ======================= add_layer_norm_regbase_welford.h =======================

__simd_vf__ inline void VFWelfordParallelFinalizeAlignVF(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                                         __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                         __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
                                                         uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                         uint32_t dichotomyAddLastNum, uint32_t offset,
                                                         float reduceScale, float reduceScaleCorrection, float scale,
                                                         float scaleCorrection, float cnt, float eps)
{
    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint16_t dichotomyAddReminderLoopCount = CeilDivCallee(dichotomyAddReminder, VL_FP32);
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
    RegTensor<float> dichotomyAddMeanL;
    RegTensor<float> dichotomyAddMeanR;
    RegTensor<float> dichotomyAddVarL;
    RegTensor<float> dichotomyAddVarR;
    RegTensor<float> sumMean;
    RegTensor<float> mean;
    RegTensor<float> sumVar;
    RegTensor<float> var;
    RegTensor<float> deltaL;
    RegTensor<float> deltaR;
    RegTensor<float> one;
    RegTensor<float> rstd;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0 = dichotomyAddReminder;
    // 计算mean
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + i, mean, pregMerge);
    }

    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(mean, mean, scaleCorrection, pregMerge);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    sreg0 = dichotomyAddReminder;
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);

        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + i, var, pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScaleCorrection, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

template <typename X1_TYPE, typename X2_TYPE, typename GAMMA_TYPE, typename BETA_TYPE, typename BIAS_TYPE,
          int TILING_KEY>
__simd_vf__ inline void VFCalcYWelfordVF(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                         __ubuf__ BIAS_TYPE* biasAddr, __ubuf__ BETA_TYPE* betaAddr,
                                         __ubuf__ GAMMA_TYPE* gammaAddr, float mean, float rstd,
                                         __ubuf__ BIAS_TYPE* yOutAddr, __ubuf__ BIAS_TYPE* xOutAddr, uint32_t colsCount,
                                         uint32_t vlFp32)
{
    uint16_t colsLoopCount = CeilDivCallee(colsCount, vlFp32);
    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    MaskReg pregLoop;

    uint32_t sreg0 = colsCount;
    for (uint16_t i = 0; i < colsLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
            x1Addr, x2Addr, biasAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32), static_cast<uint32_t>(i * vlFp32),
            static_cast<uint32_t>(i * vlFp32));
        StoreRegToOutputCallee(xOutAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32));
        LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
        Adds(x, x, mean, pregLoop);
        Muls(y, x, rstd, pregLoop);
        Mul(y, y, gamma, pregLoop);
        Add(y, y, beta, pregLoop);
        StoreRegToOutputCallee(yOutAddr, y, pregLoop, static_cast<uint32_t>(i * vlFp32));
    }
}

// ======================= add_layer_norm_regbase_full_load.h =======================

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY, bool isMix>
__simd_vf__ inline void VFAddFrontendVF(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                        __ubuf__ BIAS_TYPE* biasAddr, __ubuf__ BIAS_TYPE* xOutAddr,
                                        __ubuf__ float* x32Addr, uint16_t rowsCount, uint32_t vlFp32,
                                        uint32_t colsPerLoop, uint16_t colsLoopCount, uint32_t colsPerLoopAlign,
                                        uint32_t colsPerLoopAlignB16, uint32_t colsPerLoopAlignB32,
                                        uint32_t colsPerLoopAlignBias)
{
    RegTensor<float> x;
    MaskReg pregLoop;
    for (uint16_t k = 0; k < rowsCount; k++) {
        uint32_t sreg0 = colsPerLoop;
        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            if constexpr (isMix) {
                if constexpr (IS_BIAS_BROADCAST) {
                    LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
                        x1Addr, x2Addr, biasAddr, x, pregLoop,
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB16),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB16), static_cast<uint32_t>(i * vlFp32));
                } else {
                    LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
                        x1Addr, x2Addr, biasAddr, x, pregLoop,
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB16),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB16),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB16));
                }
                StoreRegToOutputCallee(xOutAddr, x, pregLoop,
                                       static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignBias));
                StoreAlign((__ubuf__ float*)x32Addr + static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB32), x,
                           pregLoop);
            } else {
                if constexpr (IS_BIAS_BROADCAST) {
                    LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
                        x1Addr, x2Addr, biasAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign), static_cast<uint32_t>(i * vlFp32));
                } else {
                    LoadInputsToReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(
                        x1Addr, x2Addr, biasAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign),
                        static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign));
                }
                StoreRegToOutputCallee(xOutAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign));
                StoreAlign((__ubuf__ float*)x32Addr + static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign), x,
                           pregLoop);
            }
        }
    }
}

__simd_vf__ inline void CalculateMeanVarRLessThanVLVF(__ubuf__ float* xInUb, __ubuf__ float* meanInUb,
                                                      __ubuf__ float* rstdInUb, uint16_t currentANum,
                                                      uint32_t reduceNum, float n, float nCorrectionFactor,
                                                      uint32_t aStride)
{
    RegTensor<float> x;
    RegTensor<float> meanSum;
    RegTensor<float> mean;
    RegTensor<float> meanBrc;
    RegTensor<float> xMeanSub;
    RegTensor<float> square;
    RegTensor<float> varSum;
    RegTensor<float> var;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    uint32_t sreg0 = reduceNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
        NormCommon::LoadRegForDtypeCallee(xInUb, x, pregLoop, static_cast<uint32_t>(aIdx * aStride));
        Muls(meanSum, x, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregLoop);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + aIdx, mean, pregOne);

        Duplicate(meanBrc, mean, pregFull);
        Sub(xMeanSub, x, meanBrc, pregLoop);
        Mul(square, xMeanSub, xMeanSub, pregLoop);
        Muls(varSum, square, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregLoop);
        Muls(var, var, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + aIdx, var, pregOne);
    }
}

__simd_vf__ inline void CalculateMeanVarRLessThanTwoVLVF(__ubuf__ float* xInUb, __ubuf__ float* meanInUb,
                                                         __ubuf__ float* rstdInUb, uint16_t currentANum,
                                                         uint32_t VL_B32, uint32_t reduceNum, float n,
                                                         float nCorrectionFactor, uint32_t aStride, uint32_t aTail)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> meanSum1;
    RegTensor<float> meanSum2;
    RegTensor<float> meanSum;
    RegTensor<float> mean;
    RegTensor<float> meanBrc;
    RegTensor<float> xMeanSub1;
    RegTensor<float> xSubMeanHi;
    RegTensor<float> square1;
    RegTensor<float> square2;
    RegTensor<float> varSum1;
    RegTensor<float> varSum2;
    RegTensor<float> varSum;
    RegTensor<float> var;

    MaskReg pregTail = UpdateMask<float>(aTail);
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
        NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, static_cast<uint32_t>(aIdx * aStride));
        NormCommon::LoadRegForDtypeCallee(xInUb + VL_B32, x2, pregTail, static_cast<uint32_t>(aIdx * aStride));
        Muls(meanSum1, x1, n, pregFull);
        Muls(meanSum2, x2, n, pregTail);
        Add(meanSum, meanSum1, meanSum2, pregFull);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + aIdx, mean, pregOne);

        Duplicate(meanBrc, mean, pregFull);
        Sub(xMeanSub1, x1, meanBrc, pregFull);
        Sub(xSubMeanHi, x2, meanBrc, pregTail);
        Mul(square1, xMeanSub1, xMeanSub1, pregFull);
        Mul(square2, xSubMeanHi, xSubMeanHi, pregTail);
        Muls(varSum1, square1, n, pregFull);
        Muls(varSum2, square2, n, pregTail);
        Add(varSum, varSum1, varSum2, pregFull);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
        Muls(var, var, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + aIdx, var, pregOne);
    }
}

// UB 数据依赖，合并为单个 VF 体顺序执行，两段各自以花括号隔离保持原声明不变）
template <int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void CalculateMeanVarRCommonVF(__ubuf__ float* xInUb, __ubuf__ float* meanInUb,
                                                  __ubuf__ float* rstdInUb, __ubuf__ float* tmpUb, uint16_t currentANum,
                                                  uint32_t VL_B32, float n, float nCorrectionFactor, uint32_t aStride,
                                                  uint32_t binaryAddQuotient, uint16_t binaryAddQuotientLoop,
                                                  uint32_t lastBinaryAddNum, uint32_t lastBinaryAddNumTmp,
                                                  uint32_t lastBinaryAddNumAlign, uint32_t binaryAddTailNum,
                                                  uint16_t binaryAddRemainderCeilLoop,
                                                  uint16_t binaryAddRemainderFloorLoop)
{
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> meanSum;
        RegTensor<float> mean;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
            uint32_t sregRemainder = binaryAddTailNum;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregFull);
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + r), mean, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregLoop);
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Muls(x1, x1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), mean,
                    pregOne);
            }
        }

        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregLast);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + aIdx, mean, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
                uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
                MaskReg pregLast = UpdateMask<float>(lastTailNum);
                RegTensor<float> shlReg;
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + aIdx, mean, pregOne);
            }
        }
    }
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> mean;
        RegTensor<float> xMeanSub1;
        RegTensor<float> xSubMeanHi;
        RegTensor<float> square1;
        RegTensor<float> square2;
        RegTensor<float> varSum;
        RegTensor<float> var;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanInUb + aIdx);
            uint32_t sregRemainder = binaryAddTailNum;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xSubMeanHi, x2, mean, pregFull);
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xSubMeanHi, xSubMeanHi, pregFull);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregFull);
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + r), var, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xSubMeanHi, x2, mean, pregLoop);
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xSubMeanHi, xSubMeanHi, pregLoop);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregLoop);
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), var,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + aIdx * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Muls(square1, square1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, square1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), var,
                    pregOne);
            }
        }

        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNumTmp);
            for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregLast);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + aIdx, var, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t aIdx = 0; aIdx < currentANum; aIdx++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(aIdx * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + aIdx, var, pregOne);
            }
        }
    }
}

template <typename GAMMA_TYPE, typename BETA_TYPE, typename BIAS_TYPE, bool isMix>
__simd_vf__ inline void VFCalcYFullLoadVF(__ubuf__ float* x32Addr, __ubuf__ BETA_TYPE* betaAddr,
                                          __ubuf__ GAMMA_TYPE* gammaAddr, __ubuf__ float* meanAddr,
                                          __ubuf__ float* rstdAddr, __ubuf__ BIAS_TYPE* yOutAddr, uint32_t rowsCount,
                                          uint32_t colsCount, uint32_t vlFp32, uint16_t colsLoopCount,
                                          uint32_t colsPerLoopAlign, uint32_t colsPerLoopAlignB32,
                                          uint32_t colsPerLoopAlignBias)
{
    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    MaskReg pregLoop;

    for (uint16_t k = 0; k < static_cast<uint16_t>(rowsCount); k++) {
        uint32_t sreg0 = colsCount;
        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
            if constexpr (isMix) {
                LoadAlign(x, (__ubuf__ float*)x32Addr + static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignB32));
            } else {
                LoadAlign(x, (__ubuf__ float*)x32Addr + static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign));
            }
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, ((__ubuf__ float*)meanAddr + k));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, ((__ubuf__ float*)rstdAddr + k));
            Sub(x, x, mean, pregLoop);
            Mul(y, x, rstd, pregLoop);
            Mul(y, y, gamma, pregLoop);
            Add(y, y, beta, pregLoop);
            if constexpr (isMix) {
                StoreRegToOutputCallee(yOutAddr, y, pregLoop,
                                       static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlignBias));
            } else {
                StoreRegToOutputCallee(yOutAddr, y, pregLoop, static_cast<uint32_t>(i * vlFp32 + k * colsPerLoopAlign));
            }
        }
    }
}

} // namespace AddLayerNorm

#endif // ADD_LAYER_NORM_VF_H
