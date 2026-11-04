/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */
// 本文件仅供宿主头（*_regbase_*.h / *_base.h）包含，不可直接 include：
// 文件内使用的类型/常量（如 V_LENGTH、MeanVarLocalAddr）定义在宿头及其包含链上。

/*!
 * \file add_layer_norm_quant_vf.h
 * \brief AddLayerNormQuant 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的
 * __simd_callee__ 辅助函数。
 *
 *
 * LoadGammaBeta / LoadInputsToReg / StoreRegToOutput 的 __simd_callee__
 * 变体复制自 add_layer_norm_regbase_common.h（AddLayerNorm 命名空间）：其
 * __aicore__ 原版仍被 add_layer_norm 等算子的非 VF
 * 上下文调用，必须保持不动，故在此为本算子 VF 另建变体。 DichotomyAddCallee
 * 复制自 norm_common 的 NormCommon::DichotomyAdd（同理，原版保留）。
 */

#ifndef ADD_LAYER_NORM_QUANT_VF_H_
#define ADD_LAYER_NORM_QUANT_VF_H_

#include "../add_layer_norm_quant_regbase_helper.h"
#include "kernel_operator.h"

namespace AddLayerNormQuantRegbase {

using AscendC::Reg::Add;
using AscendC::Reg::AddrReg;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::Div;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

// __simd_callee__ 辅助函数（仅被下方 VF 体内调用）

// LoadInputsToRegWithBias 的 __simd_callee__ 变体（原版在 AddLayerNorm
// 命名空间，供非 VF 上下文调用）
template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                          __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                          MaskReg& preg, uint32_t offset0, uint32_t offset1,
                                                          uint32_t offset2)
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

// LoadInputsToRegWithBiasNone 的 __simd_callee__ 变体
template <typename X1_TYPE, typename X2_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasNoneCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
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

// LoadInputsToReg 的 __simd_callee__ 变体（分发逻辑与原版一致）
template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToRegCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                  __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    if constexpr (IS_BIAS_NONE) {
        LoadInputsToRegWithBiasNoneCallee(x1Addr, x2Addr, dst, preg, offset0, offset1);
    } else {
        LoadInputsToRegWithBiasCallee(x1Addr, x2Addr, biasAddr, dst, preg, offset0, offset1, offset2);
    }
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasAddrRegCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                                 __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                                 MaskReg& preg, AddrReg& offset0, AddrReg& offset1,
                                                                 AddrReg& offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr, offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr, offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }

    if constexpr (IsSameType<BIAS_TYPE, float>::value) {
        LoadAlign(biasFp32, (__ubuf__ BIAS_TYPE*)biasAddr, offset2);
    } else {
        RegTensor<BIAS_TYPE> bias;
        LoadAlign<BIAS_TYPE, LoadDist::DIST_UNPACK_B16>(bias, (__ubuf__ BIAS_TYPE*)biasAddr, offset2);
        Cast<float, BIAS_TYPE, castTraitB162B32>(biasFp32, bias, preg);
    }
    Add<float>(dst, x2Fp32, biasFp32, preg);

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr, offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr, offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }
    Add<float>(dst, dst, x1Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasNoneAddrRegCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                                     RegTensor<float>& dst, MaskReg& preg,
                                                                     AddrReg& offset0, AddrReg& offset1)
{
    RegTensor<float> x1Fp32, x2Fp32;

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr, offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr, offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr, offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr, offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }
    Add<float>(dst, x1Fp32, x2Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
// bias 广播混合变体：x1/x2 AddrReg 寻址，bias 已在基址中（广播场景偏移恒 0），直接对基址加载
__simd_callee__ inline void LoadInputsToRegAddrRegBiasBaseCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                                 __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                                 MaskReg& preg, AddrReg& offset0, AddrReg& offset1)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr, offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr, offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }

    if constexpr (IsSameType<BIAS_TYPE, float>::value) {
        LoadAlign(biasFp32, (__ubuf__ BIAS_TYPE*)biasAddr);
    } else {
        RegTensor<BIAS_TYPE> bias;
        LoadAlign<BIAS_TYPE, LoadDist::DIST_UNPACK_B16>(bias, (__ubuf__ BIAS_TYPE*)biasAddr);
        Cast<float, BIAS_TYPE, castTraitB162B32>(biasFp32, bias, preg);
    }

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr, offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr, offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }

    Add(dst, x1Fp32, x2Fp32, preg);
    Add(dst, dst, biasFp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToRegAddrRegCallee(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                         __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                         MaskReg& preg, AddrReg& offset0, AddrReg& offset1,
                                                         AddrReg& offset2)
{
    if constexpr (IS_BIAS_NONE) {
        LoadInputsToRegWithBiasNoneAddrRegCallee(x1Addr, x2Addr, dst, preg, offset0, offset1);
    } else {
        LoadInputsToRegWithBiasAddrRegCallee(x1Addr, x2Addr, biasAddr, dst, preg, offset0, offset1, offset2);
    }
}

// LoadGammaBeta 的 __simd_callee__ 变体（原版在 AddLayerNorm 命名空间，供非 VF
// 上下文调用）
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

// StoreRegToOutput 的 __simd_callee__ 变体（原版在 AddLayerNorm 命名空间，供非
// VF 上下文调用）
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

template <typename T>
__simd_callee__ inline void StoreRegToOutputAddrRegCallee(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& preg,
                                                          AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> dst;
        Cast<half, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dstAddr, dst, offset, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> dst;
        Cast<bfloat16_t, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)dstAddr, dst, offset, preg);
    } else {
        StoreAlign((__ubuf__ float*)dstAddr, src, offset, preg);
    }
}

// NormCommon::DichotomyAdd 的 __simd_callee__ 变体（原版在 norm_common
// 共享文件，供非 VF 上下文调用）
__simd_callee__ inline void DichotomyAddCallee(RegTensor<float>& dstReg, __ubuf__ float* src, uint16_t outerLoop,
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

template <typename X1_TYPE, int32_t TILING_KEY>
__simd_vf__ inline void AddLayerNormQuantMeanVarFastVF(MeanVarLocalAddr<X1_TYPE> localAddr, float colsNumFp,
                                                       uint16_t rowsCount, uint32_t colsPerLoop,
                                                       uint32_t colsPerLoopAlign)
{
    RegTensor<float> x;
    RegTensor<float> xFactor;
    RegTensor<float> mean;

    RegTensor<float> y;
    RegTensor<float> yFactor;
    RegTensor<float> var;

    RegTensor<float> colsNum;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    uint32_t sreg0 = colsPerLoop;
    MaskReg pregLoop = UpdateMask<float>(sreg0);

    Duplicate(colsNum, colsNumFp, pregMain);
    for (uint16_t i = 0; i < rowsCount; i++) {
        if constexpr (IS_BIAS_BROADCAST) {
            LoadInputsToRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                localAddr.x1Addr, localAddr.x2Addr, localAddr.biasAddr, x, pregLoop,
                static_cast<uint32_t>(i * colsPerLoopAlign), static_cast<uint32_t>(i * colsPerLoopAlign), 0);
        } else {
            LoadInputsToRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                localAddr.x1Addr, localAddr.x2Addr, localAddr.biasAddr, x, pregLoop,
                static_cast<uint32_t>(i * colsPerLoopAlign), static_cast<uint32_t>(i * colsPerLoopAlign),
                static_cast<uint32_t>(i * colsPerLoopAlign));
        }
        // save xOut
        StoreRegToOutputCallee(localAddr.xOutAddr, x, pregLoop, static_cast<uint32_t>(i * colsPerLoopAlign));
        // save x32
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, colsPerLoopAlign);
        StoreAlign((__ubuf__ float*)localAddr.x32Addr, x, arOff0, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Mul(xFactor, x, colsNum, pregLoop);
#else
        Div<float, &divHighPrecMode>(xFactor, x, colsNum, pregLoop);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, xFactor, pregLoop);

        // save mean
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.meanAddr, mean, arOff1,
                                                             pregMerge);

        Duplicate(mean, mean, pregMain);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Axpy(x, mean, (float)-1.0, pregLoop);
#else
        Muls(mean, mean, (float)-1.0, pregMain);
        // xDelta = x - mean
        Add(x, x, mean, pregLoop);
#endif
        Mul(y, x, x, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Mul(yFactor, y, colsNum, pregLoop);
#else
        Div<float, &divHighPrecMode>(yFactor, y, colsNum, pregLoop);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(var, yFactor, pregLoop);
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.varAddr, var, arOff2,
                                                             pregMerge);
    }
}

// （块外导出的标量由宿主计算后传参；Load/Store helper 改用 __simd_callee__
// 变体）
template <typename X1_TYPE, int32_t TILING_KEY>
__simd_vf__ inline void AddLayerNormQuantMeanVarVF(MeanVarLocalAddr<X1_TYPE> localAddr, __ubuf__ float* binaryAddAddr,
                                                   float colsNumFp, uint16_t rowsCount, uint32_t colsPerLoopAlign,
                                                   uint32_t vlFp32, int64_t binaryAddRemainder,
                                                   uint16_t binaryAddRemainderLoop, uint16_t binaryAddQuotientLoop,
                                                   uint16_t binaryAddLoopMean, uint16_t binaryAddLoopVar,
                                                   uint64_t binaryAddLastNum, uint32_t binaryAddOffset,
                                                   uint16_t binaryAddKLoop)
{
    RegTensor<float> x;
    RegTensor<float> meanTemp;
    RegTensor<float> mean;

    RegTensor<float> x1;
    RegTensor<float> y1;
    RegTensor<float> y1Pow;
    RegTensor<float> varTemp;
    RegTensor<float> var;

    RegTensor<float> binaryAddQ;
    RegTensor<float> binaryAddR;
    RegTensor<float> vlMean;

    RegTensor<float> binaryAddQPow;
    RegTensor<float> binaryAddRPow;
    RegTensor<float> vlVar;

    RegTensor<float> colsNum;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    Duplicate(colsNum, colsNumFp, pregMain);

    for (uint16_t k = 0; k < rowsCount; k++) {
        uint32_t sreg0 = binaryAddRemainder;
        for (uint16_t i = 0; i < (uint16_t)(binaryAddRemainderLoop - 1); i++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            AddrReg x2Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            if constexpr (IS_BIAS_BROADCAST) {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(localAddr.x1Addr, localAddr.x2Addr,
                                                                                    localAddr.biasAddr, binaryAddQ,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + binaryAddOffset, localAddr.x2Addr + binaryAddOffset,
                    localAddr.biasAddr + binaryAddOffset, binaryAddR, pregLoop, x1Off, x2Off, biasOff);
            } else {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(localAddr.x1Addr, localAddr.x2Addr,
                                                                                    localAddr.biasAddr, binaryAddQ,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + binaryAddOffset, localAddr.x2Addr + binaryAddOffset,
                    localAddr.biasAddr + binaryAddOffset, binaryAddR, pregLoop, x1Off, x2Off, biasOff);
            }
            // save xOut
            AddrReg xOutOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr, binaryAddQ, pregLoop, xOutOff);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + binaryAddOffset, binaryAddR, pregLoop, xOutOff);
            // save x32
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            StoreAlign(localAddr.x32Addr, binaryAddQ, x32Off, pregLoop);
            StoreAlign(localAddr.x32Addr + binaryAddOffset, binaryAddR, x32Off, pregLoop);

            Div<float, &divHighPrecMode>(binaryAddQ, binaryAddQ, colsNum, pregLoop);
            Div<float, &divHighPrecMode>(binaryAddR, binaryAddR, colsNum, pregLoop);

            Add(binaryAddQ, binaryAddQ, binaryAddR, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, binaryAddQ, pregLoop);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binaryAddAddr, vlMean, arOff3, pregMerge);
        }
        {
            pregLoop = UpdateMask<float>(sreg0);
            uint32_t firstOff = static_cast<uint32_t>((binaryAddRemainderLoop - 1) * vlFp32);
            uint32_t kOff = static_cast<uint32_t>(k * colsPerLoopAlign);
            if constexpr (IS_BIAS_BROADCAST) {
                AddLayerNorm::LoadInputsToReg<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + firstOff, localAddr.x2Addr + firstOff, localAddr.biasAddr + firstOff, binaryAddQ,
                    pregMain, kOff, kOff, 0);
                AddLayerNorm::LoadInputsToReg<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + firstOff + binaryAddOffset, localAddr.x2Addr + firstOff + binaryAddOffset,
                    localAddr.biasAddr + firstOff + binaryAddOffset, binaryAddR, pregLoop, kOff, kOff, 0);
            } else {
                AddLayerNorm::LoadInputsToReg<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + firstOff, localAddr.x2Addr + firstOff, localAddr.biasAddr + firstOff, binaryAddQ,
                    pregMain, kOff, kOff, kOff);
                AddLayerNorm::LoadInputsToReg<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + firstOff + binaryAddOffset, localAddr.x2Addr + firstOff + binaryAddOffset,
                    localAddr.biasAddr + firstOff + binaryAddOffset, binaryAddR, pregLoop, kOff, kOff, kOff);
            }
            AddLayerNorm::StoreRegToOutputCallee<X1_TYPE>(localAddr.xOutAddr + firstOff, binaryAddQ, pregMain, kOff);
            AddLayerNorm::StoreRegToOutputCallee<X1_TYPE>(localAddr.xOutAddr + firstOff + binaryAddOffset, binaryAddR,
                                                          pregLoop, kOff);
            StoreAlign(localAddr.x32Addr + firstOff + kOff, binaryAddQ, pregMain);
            StoreAlign(localAddr.x32Addr + firstOff + binaryAddOffset + kOff, binaryAddR, pregLoop);

            Div<float, &divHighPrecMode>(binaryAddQ, binaryAddQ, colsNum, pregMain);
            Div<float, &divHighPrecMode>(binaryAddR, binaryAddR, colsNum, pregLoop);

            Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, binaryAddQ, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddAddr + static_cast<uint32_t>(binaryAddRemainderLoop - 1)), vlMean, pregMerge);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
            uint32_t loopOff = binaryAddRemainderLoop * vlFp32;
            if constexpr (IS_BIAS_BROADCAST) {
                AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                AddrReg x2Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + loopOff, localAddr.x2Addr + loopOff, localAddr.biasAddr + loopOff, x, pregMain,
                    x1Off, x2Off, biasOff);
            } else {
                AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                AddrReg x2Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + loopOff, localAddr.x2Addr + loopOff, localAddr.biasAddr + loopOff, x, pregMain,
                    x1Off, x2Off, biasOff);
            }
            AddrReg xOutOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + loopOff, x, pregMain, xOutOff);
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            StoreAlign(localAddr.x32Addr + loopOff, x, x32Off, pregMain);
            Div<float, &divHighPrecMode>(x, x, colsNum, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, x, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddAddr + static_cast<uint32_t>(binaryAddRemainderLoop + i)), vlMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint16_t curBinaryAddLoopMean = binaryAddLoopMean;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddLoopMean = curBinaryAddLoopMean / 2;
            for (uint16_t j = 0; j < curBinaryAddLoopMean; j++) {
                AscendC::Reg::AddrReg dichOff = AscendC::Reg::CreateAddrReg<float>(j, vlFp32);
                LoadAlign(binaryAddQ, binaryAddAddr, dichOff);
                LoadAlign(binaryAddR, (binaryAddAddr + static_cast<uint32_t>((j + curBinaryAddLoopMean) * vlFp32)));
                Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                StoreAlign(binaryAddAddr, binaryAddQ, dichOff, pregMain);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        {
            uint32_t meanLastMaskLen = binaryAddLastNum;
            pregLoop = UpdateMask<float>(meanLastMaskLen);
            LoadAlign(meanTemp, (binaryAddAddr));
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanTemp, pregLoop);
        }

        // batch mean
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.meanAddr, mean, arOff6,
                                                             pregMerge);

        Duplicate(mean, mean, pregMain);
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

        uint32_t sreg1 = binaryAddRemainder;
        for (uint16_t i = 0; i < (uint16_t)(binaryAddRemainderLoop - 1); i++) {
            pregLoop = UpdateMask<float>(sreg1);
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(binaryAddQ, localAddr.x32Addr, x32Off);
            LoadAlign(binaryAddR, localAddr.x32Addr + binaryAddOffset, x32Off);
            Sub(binaryAddQ, binaryAddQ, mean, pregLoop);
            Sub(binaryAddR, binaryAddR, mean, pregLoop);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregLoop);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);

            Div<float, &divHighPrecMode>(binaryAddQPow, binaryAddQPow, colsNum, pregLoop);
            Div<float, &divHighPrecMode>(binaryAddRPow, binaryAddRPow, colsNum, pregLoop);

            Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregLoop);
            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binaryAddAddr, vlVar, arOff7, pregMerge);
        }
        {
            pregLoop = UpdateMask<float>(sreg1);
            uint32_t firstOff = static_cast<uint32_t>((binaryAddRemainderLoop - 1) * vlFp32);
            AddrReg kOff = CreateAddrReg<float>(k, colsPerLoopAlign);
            LoadAlign(binaryAddQ, localAddr.x32Addr + firstOff, kOff);
            LoadAlign(binaryAddR, localAddr.x32Addr + firstOff + binaryAddOffset, kOff);
            Sub(binaryAddQ, binaryAddQ, mean, pregMain);
            Sub(binaryAddR, binaryAddR, mean, pregLoop);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregMain);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);

            Div<float, &divHighPrecMode>(binaryAddQPow, binaryAddQPow, colsNum, pregMain);
            Div<float, &divHighPrecMode>(binaryAddRPow, binaryAddRPow, colsNum, pregLoop);

            Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddAddr + static_cast<uint32_t>(binaryAddRemainderLoop - 1)), vlVar, pregMerge);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
            uint32_t loopOff = binaryAddRemainderLoop * vlFp32;
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(x1, localAddr.x32Addr + loopOff, x32Off);
            Sub(y1, x1, mean, pregMain);
            Mul(y1Pow, y1, y1, pregMain);
            Div<float, &divHighPrecMode>(y1Pow, y1Pow, colsNum, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, y1Pow, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddAddr + static_cast<uint32_t>(binaryAddRemainderLoop + i)), vlVar, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint16_t curBinaryAddLoopVar = binaryAddLoopVar;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddLoopVar = curBinaryAddLoopVar / 2;
            for (uint16_t j = 0; j < curBinaryAddLoopVar; j++) {
                AscendC::Reg::AddrReg jOff = AscendC::Reg::CreateAddrReg<float>(j, vlFp32);
                LoadAlign(binaryAddQ, binaryAddAddr, jOff);
                LoadAlign(binaryAddR, (binaryAddAddr + static_cast<uint32_t>((j + curBinaryAddLoopVar) * vlFp32)));
                Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                StoreAlign(binaryAddAddr, binaryAddQ, jOff, pregMain);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        {
            uint32_t varLastMaskLen = binaryAddLastNum;
            pregLoop = UpdateMask<float>(varLastMaskLen);
            LoadAlign(varTemp, (binaryAddAddr));
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregLoop);
            AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.varAddr, var, arOff10,
                                                                 pregMerge);
        }
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
    }
}

template <typename X1_TYPE, typename SCALE_TYPE, int32_t TILING_KEY, int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantStaticQuantYVF(
    __ubuf__ float* x32Addr, __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr, __ubuf__ X1_TYPE* betaAddr,
    __ubuf__ X1_TYPE* gammaAddr, __ubuf__ int8_t* quant1OutAddr, __ubuf__ SCALE_TYPE* scale1Addr,
    __ubuf__ int8_t* quant2OutAddr, __ubuf__ SCALE_TYPE* scale2Addr, __ubuf__ SCALE_TYPE* offset1Addr,
    __ubuf__ SCALE_TYPE* offset2Addr, uint16_t colsLoopCount, uint32_t rowsCount, uint32_t colsCount,
    uint32_t colsPerLoopAlign, uint32_t vlFp32)
{
    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    RegTensor<float> scale1;
    RegTensor<float> scale2;
    RegTensor<float> offset1;
    RegTensor<float> offset2;
    RegTensor<int8_t> quantOut1;
    RegTensor<int8_t> quantOut2;
    MaskReg pregLoop;

    for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
        uint32_t sreg0 = colsCount;
        uint32_t sreg1 = colsCount * 2;
        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
            LoadQuantParams(scale1Addr, scale1, pregLoop, static_cast<uint32_t>(i * vlFp32));
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                   LoadQuantParams(scale2Addr, scale2, pregLoop, static_cast<uint32_t>(i * vlFp32)));
            CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                                   LoadQuantParams(offset1Addr, offset1, pregLoop, static_cast<uint32_t>(i * vlFp32)));
            CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                                   LoadQuantParams(offset2Addr, offset2, pregLoop, static_cast<uint32_t>(i * vlFp32)));

            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(x, x32Addr, x32Off);
            AscendC::Reg::AddrReg kOff = AscendC::Reg::CreateAddrReg<float>(k, 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanAddr, kOff);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, rstdAddr, kOff);
            Sub(x, x, mean, pregLoop);
            Mul(y, x, rstd, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            MulDstAdd(y, gamma, beta, pregLoop);
#else
            Mul(y, y, gamma, pregLoop);
            Add(y, y, beta, pregLoop); // LayerNorm result
#endif

            // Do Quant1
            if constexpr (IS_DIV_SCALE) {
                Div(x, y, scale1, pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Div(y, y, scale2, pregLoop));
            } else {
                Mul(x, y, scale1, pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Mul(y, y, scale2, pregLoop));
            }
            CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, Add(x, x, offset1, pregLoop));
            CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, Add(y, y, offset2, pregLoop));

            Round2Int8(quantOut1, x, pregLoop);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Round2Int8(quantOut2, y, pregLoop));
            AddrReg quant1Off = CreateAddrReg<int8_t>(i, vlFp32, k, colsPerLoopAlign);
            StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(quant1OutAddr, quantOut1, quant1Off, pregLoop);
            AddrReg quant2Off = CreateAddrReg<int8_t>(i, vlFp32, k, colsPerLoopAlign);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                                                        quant2OutAddr, quantOut2, quant2Off, pregLoop)));
        }
    }
}

template <typename X1_TYPE, typename SMOOTH_TYPE, int32_t TILING_KEY, int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantNormScaleVF(__ubuf__ float* x32Addr, __ubuf__ float* meanAddr,
                                                     __ubuf__ float* rstdAddr, __ubuf__ X1_TYPE* betaAddr,
                                                     __ubuf__ X1_TYPE* gammaAddr, __ubuf__ float* outScale1Addr,
                                                     __ubuf__ SMOOTH_TYPE* smooth1Addr, __ubuf__ float* outScale2Addr,
                                                     __ubuf__ SMOOTH_TYPE* smooth2Addr, uint16_t colsLoopCount,
                                                     uint32_t rowsCount, uint32_t colsCount, uint32_t colsPerLoopAlign,
                                                     uint32_t vlFp32)
{
    constexpr float quantConst = static_cast<float>(1.0 / 127.0);

    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    RegTensor<float> smooth1;
    RegTensor<float> smooth2;

    RegTensor<float> tmpMax1;
    RegTensor<float> tmpMax2;

    RegTensor<float> outNorm1;
    RegTensor<float> outNorm2;

    RegTensor<float> outScale1;
    RegTensor<float> outScale2;

    MaskReg pregLoop;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
        uint32_t sreg0 = colsCount;
        uint32_t sreg1 = colsCount * 2;
        Duplicate(tmpMax1, static_cast<float>(0.0));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Duplicate(tmpMax2, static_cast<float>(0.0)));

        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
            CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST,
                                   LoadQuantParams(smooth1Addr, smooth1, pregLoop, static_cast<uint32_t>(i * vlFp32)));
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                   LoadQuantParams(smooth2Addr, smooth2, pregLoop, static_cast<uint32_t>(i * vlFp32)));

            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(x, x32Addr, x32Off);
            AscendC::Reg::AddrReg kOff = AscendC::Reg::CreateAddrReg<float>(k, 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanAddr, kOff);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, rstdAddr, kOff);
            Sub(x, x, mean, pregLoop);
            Mul(y, x, rstd, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            MulDstAdd(y, gamma, beta, pregLoop);
#else
            Mul(y, y, gamma, pregLoop);
            Add(y, y, beta, pregLoop); // LayerNorm result
#endif

            // Do LocalMax1:
            if constexpr (IS_SCALE2_EXIST) {
                Mul(outNorm1, y, smooth1, pregLoop);
                Mul(outNorm2, y, smooth2, pregLoop);
                Abs(outNorm1, outNorm1, pregLoop);
                Abs(outNorm2, outNorm2, pregLoop);
                Max(tmpMax1, tmpMax1, outNorm1, pregAll);
                Max(tmpMax2, tmpMax2, outNorm2, pregAll);
            } else {
                CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, Mul(y, y, smooth1, pregLoop));
                Abs(outNorm1, y, pregLoop);
                Max(tmpMax1, tmpMax1, outNorm1, pregAll);
            }
            StoreAlign(x32Addr, y, x32Off, pregLoop);
        }
        // compute row max
        Reduce<AscendC::Reg::ReduceType::MAX>(outScale1, tmpMax1, pregAll);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Reduce<AscendC::Reg::ReduceType::MAX>(outScale2, tmpMax2, pregAll));
        // compute scale
        Muls(outScale1, outScale1, quantConst, pregOne);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Muls(outScale2, outScale2, quantConst, pregOne));

        AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outScale1Addr, outScale1, arOff15, pregOne);

        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                                                    outScale2Addr + static_cast<uint32_t>(k), outScale2, pregOne)));
    }
}

template <typename X1_TYPE, typename SMOOTH_TYPE, int32_t TILING_KEY, int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantDynamicQuantYVF(__ubuf__ float* x32Addr, __ubuf__ float* outScale1Addr,
                                                         __ubuf__ int8_t* y1Addr, __ubuf__ SMOOTH_TYPE* smooth1Addr,
                                                         __ubuf__ SMOOTH_TYPE* smooth2Addr,
                                                         __ubuf__ float* outScale2Addr, __ubuf__ int8_t* y2Addr,
                                                         uint16_t colsLoopCount, uint32_t rowsCount, uint32_t colsCount,
                                                         uint32_t colsPerLoopAlign, uint32_t vlFp32)
{
    RegTensor<float> x;
    RegTensor<float> outScale1;
    RegTensor<float> outScale2;
    RegTensor<float> smooth1;
    RegTensor<float> smooth2;
    RegTensor<int8_t> q1;
    RegTensor<int8_t> q2;

    MaskReg pregLoop;

    for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
        uint32_t sreg0 = colsCount;
        uint32_t sreg1 = colsCount * 2;
        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(x, x32Addr, x32Off);
            AscendC::Reg::AddrReg arOff16 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(outScale1, outScale1Addr, arOff16);

            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (LoadAlign<float, LoadDist::DIST_BRC_B32>(
                                                        outScale2, (outScale2Addr + static_cast<uint32_t>(k)))));

            if constexpr (IS_SCALE2_EXIST) {
                // Dual Quant need to re-compute smooth
                LoadQuantParams(smooth1Addr, smooth1, pregLoop, static_cast<uint32_t>(i * vlFp32));
                LoadQuantParams(smooth2Addr, smooth2, pregLoop, static_cast<uint32_t>(i * vlFp32));
                ComputeDynamicQuantWithSmooth(q1, x, smooth1, outScale1, pregLoop);
                ComputeDynamicQuantWithSmooth(q2, x, smooth2, outScale2, pregLoop);
            } else {
                ComputeDynamicQuantWithOutSmooth(q1, x, outScale1, pregLoop);
            }
            AddrReg y1Off = CreateAddrReg<int8_t>(i, vlFp32, k, colsPerLoopAlign);
            StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y1Addr, q1, y1Off, pregLoop);
            AddrReg y2Off = CreateAddrReg<int8_t>(i, vlFp32, k, colsPerLoopAlign);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                   (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y2Addr, q2, y2Off, pregLoop)));
        }
    }
}

template <typename X1_TYPE, typename SCALE_TYPE, int32_t TILING_KEY, int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantWelfordStaticYVF(
    __ubuf__ X1_TYPE* x1Addr, __ubuf__ X1_TYPE* x2Addr, __ubuf__ X1_TYPE* biasAddr, __ubuf__ X1_TYPE* betaAddr,
    __ubuf__ X1_TYPE* gammaAddr, __ubuf__ SCALE_TYPE* scale1Addr, __ubuf__ int8_t* quant1OutAddr,
    __ubuf__ int8_t* quant2OutAddr, __ubuf__ SCALE_TYPE* scale2Addr, __ubuf__ SCALE_TYPE* offset1Addr,
    __ubuf__ SCALE_TYPE* offset2Addr, float mean, float rstd, uint16_t colsLoopCount, uint32_t colsCount,
    uint32_t vlFp32)
{
    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    RegTensor<float> scale1;
    RegTensor<float> scale2;
    RegTensor<float> offset1;
    RegTensor<float> offset2;
    RegTensor<int8_t> quantOut1;
    RegTensor<int8_t> quantOut2;

    MaskReg pregLoop;

    uint32_t sreg0 = colsCount;
    for (uint16_t i = 0; i < colsLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputsToRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
            x1Addr, x2Addr, biasAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32), static_cast<uint32_t>(i * vlFp32),
            static_cast<uint32_t>(i * vlFp32));
        LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
        LoadQuantParams(scale1Addr, scale1, pregLoop, static_cast<uint32_t>(i * vlFp32));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               LoadQuantParams(scale2Addr, scale2, pregLoop, static_cast<uint32_t>(i * vlFp32)));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                               LoadQuantParams(offset1Addr, offset1, pregLoop, static_cast<uint32_t>(i * vlFp32)));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                               LoadQuantParams(offset2Addr, offset2, pregLoop, static_cast<uint32_t>(i * vlFp32)));

        Adds(x, x, mean, pregLoop);
        Muls(y, x, rstd, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        MulDstAdd(y, gamma, beta, pregLoop);
#else
        Mul(y, y, gamma, pregLoop);
        Add(y, y, beta, pregLoop); // LayerNorm result
#endif

        // Do Quant1
        if constexpr (IS_DIV_SCALE) {
            Div(x, y, scale1, pregLoop);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Div(y, y, scale2, pregLoop));
        } else {
            Mul(x, y, scale1, pregLoop);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Mul(y, y, scale2, pregLoop));
        }
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, Add(x, x, offset1, pregLoop));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, Add(y, y, offset2, pregLoop));

        Round2Int8(quantOut1, x, pregLoop);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Round2Int8(quantOut2, y, pregLoop));

        AscendC::Reg::AddrReg arOff17 = AscendC::Reg::CreateAddrReg<int8_t>(i, vlFp32);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(quant1OutAddr, quantOut1, arOff17, pregLoop);

        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                                   quant2OutAddr + static_cast<uint32_t>(i * vlFp32), quantOut2, pregLoop)));
    }
}

template <typename X1_TYPE, typename SMOOTH_TYPE, int32_t TILING_KEY, int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantWelfordNormVF(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X1_TYPE* x2Addr,
                                                       __ubuf__ X1_TYPE* biasAddr, __ubuf__ X1_TYPE* betaAddr,
                                                       __ubuf__ X1_TYPE* gammaAddr, __ubuf__ SMOOTH_TYPE* smooth1Addr,
                                                       __ubuf__ SMOOTH_TYPE* smooth2Addr, __ubuf__ float* meanAddr,
                                                       __ubuf__ float* rstdAddr, __ubuf__ float* smoothedNorm1Addr,
                                                       __ubuf__ float* smoothedNorm2Addr, __ubuf__ float* localMax1Addr,
                                                       __ubuf__ float* localMax2Addr, uint16_t colsLoopCount,
                                                       uint32_t colsCount, uint32_t vlFp32)
{
    RegTensor<float> x;
    RegTensor<float> y;
    RegTensor<float> beta;
    RegTensor<float> gamma;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> smooth1;
    RegTensor<float> smooth2;

    RegTensor<float> tmp1;
    RegTensor<float> tmp2;

    RegTensor<float> tmpMax1;
    RegTensor<float> tmpMax2;

    RegTensor<float> outNorm1;
    RegTensor<float> outNorm2;

    MaskReg pregLoop;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    uint32_t sreg0 = colsCount;

    // Locad mean/rstd/localMax12
    LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, (meanAddr));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, (rstdAddr));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(tmpMax1, (localMax1Addr));
    if constexpr (IS_SCALE2_EXIST) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(tmpMax2, (localMax2Addr));
    }
    for (uint16_t i = 0; i < colsLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputsToRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
            x1Addr, x2Addr, biasAddr, x, pregLoop, static_cast<uint32_t>(i * vlFp32), static_cast<uint32_t>(i * vlFp32),
            static_cast<uint32_t>(i * vlFp32));
        LoadGammaBetaCallee(gammaAddr, betaAddr, gamma, beta, pregLoop, static_cast<uint32_t>(i * vlFp32));
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST,
                               LoadQuantParams(smooth1Addr, smooth1, pregLoop, static_cast<uint32_t>(i * vlFp32)));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               LoadQuantParams(smooth2Addr, smooth2, pregLoop, static_cast<uint32_t>(i * vlFp32)));

        Sub(x, x, mean, pregLoop);
        Mul(y, x, rstd, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        MulDstAdd(y, gamma, beta, pregLoop);
#else
        Mul(y, y, gamma, pregLoop);
        Add(y, y, beta, pregLoop); // LayerNorm result
#endif

        // Do LocalMax1:
        if constexpr (IS_SCALE2_EXIST) {
            Mul(outNorm1, y, smooth1, pregLoop);
            Mul(outNorm2, y, smooth2, pregLoop);
            Abs(tmp1, outNorm1, pregLoop);
            Abs(tmp2, outNorm2, pregLoop);
            Max(tmpMax1, tmp1, tmpMax1, pregAll);
            Max(tmpMax2, tmp2, tmpMax2, pregAll);
            AscendC::Reg::AddrReg iOff = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
            StoreAlign(smoothedNorm1Addr, outNorm1, iOff, pregLoop);
            StoreAlign(smoothedNorm2Addr, outNorm2, iOff, pregLoop);
        } else {
            CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, Mul(y, y, smooth1, pregLoop));
            Abs(outNorm1, y, pregLoop);
            Max(tmpMax1, tmpMax1, outNorm1, pregAll);
            AscendC::Reg::AddrReg arOff20 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
            StoreAlign(smoothedNorm1Addr, y, arOff20, pregLoop);
        }
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(tmpMax1, tmpMax1, pregAll);
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Reduce<AscendC::Reg::ReduceType::MAX>(tmpMax2, tmpMax2, pregAll));

    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(localMax1Addr, tmpMax1, pregOne);
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                           (StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(localMax2Addr, tmpMax2, pregOne)));
}

template <int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantWelfordScaleVF(__ubuf__ float* localMax1Addr, __ubuf__ float* localMax2Addr,
                                                        __ubuf__ float* outScale1Addr, __ubuf__ float* outScale2Addr)
{
    constexpr float quantConst = static_cast<float>(1.0 / 127.0);

    RegTensor<float> localMax1;
    RegTensor<float> localMax2;

    RegTensor<float> outScale1;
    RegTensor<float> outScale2;

    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    // Locad mean/rstd/localMax12
    LoadAlign<float, LoadDist::DIST_BRC_B32>(localMax1, (localMax1Addr));
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (LoadAlign<float, LoadDist::DIST_BRC_B32>(localMax2, (localMax2Addr))));

    Muls(outScale1, localMax1, quantConst, pregOne);
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (Muls(outScale2, localMax2, quantConst, pregOne)));

    // outScale for copyOut, LocalMax for nex compute
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outScale1Addr, outScale1, pregOne);
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                           (StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outScale2Addr, outScale2, pregOne)));
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(localMax1Addr, outScale1, pregOne);
    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                           (StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(localMax2Addr, outScale2, pregOne)));
}

template <int32_t OPT_CODE>
__simd_vf__ inline void AddLayerNormQuantWelfordQuantYVF(__ubuf__ float* smoothedNorm1Addr,
                                                         __ubuf__ float* smoothedNorm2Addr, __ubuf__ float* scale1Addr,
                                                         __ubuf__ float* scale2Addr, __ubuf__ int8_t* y1Addr,
                                                         __ubuf__ int8_t* y2Addr, uint16_t colsLoopCount,
                                                         uint32_t colsCount, uint32_t vlFp32)
{
    RegTensor<float> smoothedNorm1;
    RegTensor<float> smoothedNorm2;
    RegTensor<float> scale1;
    RegTensor<float> scale2;

    RegTensor<int8_t> y1;
    RegTensor<int8_t> y2;

    MaskReg pregLoop;

    uint32_t sreg0 = colsCount;

    // Locad outScales
    LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, (scale1Addr));
    if constexpr (IS_SCALE2_EXIST) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scale2, (scale2Addr));
    }
    for (uint16_t i = 0; i < colsLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);

        AscendC::Reg::AddrReg arOff21 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
        LoadAlign(smoothedNorm1, smoothedNorm1Addr, arOff21);
        if constexpr (IS_SCALE2_EXIST) {
            AscendC::Reg::AddrReg arOff22 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
            LoadAlign(smoothedNorm2, smoothedNorm2Addr, arOff22);
        }

        ComputeDynamicQuantWithOutSmooth(y1, smoothedNorm1, scale1, pregLoop);
        if constexpr (IS_SCALE2_EXIST) {
            ComputeDynamicQuantWithOutSmooth(y2, smoothedNorm2, scale2, pregLoop);
        }

        AscendC::Reg::AddrReg arOff23 = AscendC::Reg::CreateAddrReg<int8_t>(i, vlFp32);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y1Addr, y1, arOff23, pregLoop);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                                                    y2Addr + static_cast<uint32_t>(i * vlFp32), y2, pregLoop)));
    }
}

} // namespace AddLayerNormQuantRegbase

#endif // ADD_LAYER_NORM_QUANT_VF_H_
