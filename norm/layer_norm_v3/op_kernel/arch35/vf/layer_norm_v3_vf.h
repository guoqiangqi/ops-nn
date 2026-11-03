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
 * \file layer_norm_v3_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for the kernels of
 *        layer_norm_v3_common.h / _two_pass.h / _no_reduce.h / _norm_not_equal_params.h /
 *        _two_pass_perf.h / _welford_multi_reduce.h.
 *
 * Internal implementation section of layer_norm_v3_common.h: include only from
 * layer_norm_v3_common.h (inside namespace LayerNormV3, after the shared constants
 * VL_B32 / VL_B16 / NUM_TWO / castTraitB162B32 / castTraitB322B16 are defined), so the
 * VF bodies below can reference them directly.
 *
 * Naming: "LayerNormV3<Entry>VF" is the VF body launched by the __aicore__ wrapper
 * "<Entry>" in the host files; "__simd_callee__" free functions are the VF-callable
 * variants of the __aicore__ helpers / class members, called only from VF bodies.
 */

#ifndef LAYER_NORM_V3_VF_H
#define LAYER_NORM_V3_VF_H

#include "kernel_operator.h"
#include "../../../norm_common/reduce_common_regbase.h"

using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// ======================= __simd_callee__ helpers (called only from
// the VF bodies below) =======================

// __simd_callee__ variant of the layer_norm_v3_common.h free template; only called from VF bodies.
template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src, addrReg);
    } else {
        AscendC::Reg::RegTensor<T_IN> xIn;
        LoadAlign<T_IN, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xIn, src, addrReg);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

// __simd_callee__ variant of the layer_norm_v3_common.h free template; only called from VF bodies.
template <typename T_OUT>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, AscendC::Reg::RegTensor<float>& src,
                                                    AscendC::Reg::MaskReg& preg, AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, addrReg, preg);
    } else {
        AscendC::Reg::RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
        StoreAlign<T_OUT, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xOut, addrReg, preg);
    }
}

// __simd_callee__ variant of the LayerNormV3RegbaseNoReduce member template; only called from VF bodies.
template <typename H>
__simd_callee__ inline void LoadsTensorForDtypeT(const __ubuf__ void* src, Reg::RegTensor<float>& dst,
                                                 Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<H, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, (__ubuf__ float*)src + offset);
    } else { // fp16、bf16
        RegTensor<H> xFp16;
        LoadAlign<H, LoadDist::DIST_BRC_B16>(xFp16, ((__ubuf__ H*)src + offset));
        Cast<float, H, castTraitB162B32>(dst, xFp16, preg);
    }
}

// __simd_callee__ variant of the LayerNormV3WelfordMultiReduce member template; only called from VF bodies.
template <typename DType>
__simd_callee__ inline void LoadTensorForDtype(RegTensor<float>& dst, __ubuf__ DType* src, MaskReg& preg,
                                               uint32_t offset)
{
    if constexpr (IsSameType<DType, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<DType> tmp;
        LoadAlign<DType, LoadDist::DIST_UNPACK_B16>(tmp, src + offset);
        Cast<float, DType, castTraitB162B32>(dst, tmp, preg);
    }
}

// __simd_callee__ variant of the LayerNormV3WelfordMultiReduce member template; only called from VF bodies.
template <typename DType>
__simd_callee__ inline void StoreTensorForDtype(__ubuf__ DType* dst, RegTensor<float>& src, MaskReg& preg,
                                                uint32_t offset)
{
    if constexpr (IsSameType<DType, float>::value) {
        StoreAlign<DType, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<DType> tmp;
        Cast<DType, float, castTraitB322B16>(tmp, src, preg);
        StoreAlign<DType, StoreDist::DIST_PACK_B32>(dst + offset, tmp, preg);
    }
}

// ======================= layer_norm_v3_common.h =======================

// VF body of WelfordInitialize (vlB32 is the wrapper-computed platform::GetVRegSize() /
// sizeof(float), following the "GetVRegSize is evaluated in the wrapper" rule).
__simd_vf__ inline void LayerNormV3WelfordInitializeVF(__ubuf__ float* meanPtr, __ubuf__ float* variancePtr,
                                                       uint32_t count, uint16_t loopTimes, uint32_t vlB32)
{
    Reg::RegTensor<float> xReg;
    Reg::MaskReg pMask;
    Duplicate(xReg, 0.0f);
    for (uint16_t i = 0; i < loopTimes; ++i) {
        pMask = Reg::UpdateMask<float>(count);
        StoreAlign(meanPtr + static_cast<uint32_t>(i * vlB32), xReg, pMask);
        StoreAlign(variancePtr + static_cast<uint32_t>(i * vlB32), xReg, pMask);
    }
}

// VF body of CastBatchMeanLastout (layer_norm_v3_common.h free template and
// LayerNormV3RegbaseTwoPass member share the identical body).
template <typename M>
__simd_vf__ inline void LayerNormV3CastBatchMeanLastoutVF(__ubuf__ float* batchMeanInAddr,
                                                          __ubuf__ float* batchLastoutInAddr,
                                                          __ubuf__ M* batchMeanOutAddr, __ubuf__ M* batchLastoutOutAddr,
                                                          uint64_t currentANum)
{
    constexpr uint32_t vlF32 = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t vlMean = VECTOR_REG_WIDTH / sizeof(M);
    uint32_t castCount = static_cast<uint32_t>(currentANum);
    uint16_t castLoops = static_cast<uint32_t>((castCount + vlF32 - 1) / vlF32);
    Reg::RegTensor<float> input_mean;
    Reg::RegTensor<float> input_lastout;
    Reg::RegTensor<M> output_mean;
    Reg::RegTensor<M> output_lastout;
    Reg::MaskReg pregLoop;
    for (uint16_t i = 0; i < castLoops; i++) {
        pregLoop = Reg::UpdateMask<float>(castCount);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_mean, batchMeanInAddr + vlF32 * i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_lastout, batchLastoutInAddr + vlF32 * i);
        Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
        Cast<M, float, castTraitB322B16>(output_lastout, input_lastout, pregLoop);
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>(
            (__ubuf__ M*)batchMeanOutAddr + static_cast<uint32_t>(i * vlMean), output_mean, pregLoop);
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>(
            (__ubuf__ M*)batchLastoutOutAddr + static_cast<uint32_t>(i * vlMean), output_lastout, pregLoop);
    }
}

// ======================= layer_norm_v3_no_reduce.h =======================

// VF body of LayerNormV3RegbaseNoReduce::CalculateMeanVar.
template <typename T, typename M>
__simd_vf__ inline void LayerNormV3NoReduceCalculateMeanVarVF(__ubuf__ T* xInUb, __ubuf__ M* meanInUb,
                                                              __ubuf__ float* tmpUb, uint64_t currentANum)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> xReg;
    RegTensor<float> subReg;
    RegTensor<float> varReg;
    for (uint16_t a = 0; a < aLoop; a++) {
        MaskReg pregLoop = UpdateMask<float>(sreg);
        NormCommon::LoadRegForDtypeCallee(xInUb, xReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        NormCommon::StoreRegForDtypeCallee(meanInUb, xReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        Sub(subReg, xReg, xReg, pregLoop);
        Mul(varReg, subReg, subReg, pregLoop);
        NormCommon::StoreRegForDtypeCallee(tmpUb, varReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
    }
}

// VF body of LayerNormV3RegbaseNoReduce::CalculateRstd.
template <typename M, bool IS_OUT_RSTD>
__simd_vf__ inline void LayerNormV3NoReduceCalculateRstdVF(__ubuf__ M* rstdOutUb, __ubuf__ float* tmpUb,
                                                           int64_t currentANum, float epsilon)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> varReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop = UpdateMask<float>(sreg);
    for (uint16_t a = 0; a < aLoop; a++) {
        NormCommon::LoadRegForDtypeCallee(tmpUb, varReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        if constexpr (!IS_OUT_RSTD) {
            NormCommon::StoreRegForDtypeCallee(rstdOutUb, varReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        }
        AscendC::Reg::MaskReg pregRstdAll1 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll1, epsilon);
        if constexpr (IS_OUT_RSTD) {
            NormCommon::StoreRegForDtypeCallee(rstdOutUb, rstdReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        }
        NormCommon::StoreRegForDtypeCallee(tmpUb, rstdReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
    }
}

// VF body of LayerNormV3RegbaseNoReduce::CalculateY.
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV3NoReduceCalculateYVF(__ubuf__ T* xInUb, __ubuf__ U* betaInUb, __ubuf__ U* gammaInUb,
                                                        __ubuf__ T* yOutUb, __ubuf__ float* tmpUb, int64_t currentANum)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    RegTensor<float> rstdReg;
    RegTensor<float> gammaReg;
    RegTensor<float> betaReg;
    RegTensor<float> subReg;
    MaskReg pregMask = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    if constexpr (HAS_GAMMA_FLAG) {
        LoadsTensorForDtypeT<U>(gammaInUb, gammaReg, pregMask, 1);
    }
    if constexpr (HAS_BETA_FLAG) {
        LoadsTensorForDtypeT<U>(betaInUb, betaReg, pregMask, 1);
    }
    MaskReg pregLoop = UpdateMask<float>(sreg);
    for (uint16_t a = 0; a < aLoop; a++) {
        NormCommon::LoadRegForDtypeCallee(xInUb, xReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        Sub(subReg, xReg, xReg, pregLoop);
        NormCommon::LoadRegForDtypeCallee(tmpUb, rstdReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
        Mul(yReg, subReg, rstdReg, pregLoop);
        if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
            MulDstAdd(yReg, gammaReg, betaReg, pregLoop);
        } else {
            if constexpr (HAS_GAMMA_FLAG) {
                Mul(yReg, yReg, gammaReg, pregLoop);
            }
            if constexpr (HAS_BETA_FLAG) {
                Add(yReg, yReg, betaReg, pregLoop);
            }
        }
        NormCommon::StoreRegForDtypeCallee(yOutUb, yReg, pregLoop, static_cast<uint32_t>(a * VL_B32));
    }
}

// ======================= layer_norm_v3_norm_not_equal_params.h /
// layer_norm_v3_two_pass_perf.h (identical shared bodies) =======================

// VF body of CalculateMeanVarRLessThanVL (shared by
// LayerNormV3RegbaseNormNotEqualParams and LayerNormV3RegbaseTwoPassPerf).
template <typename T>
__simd_vf__ inline void LayerNormV3CalculateMeanVarRLessThanVLVF(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                                 __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                                 uint16_t currentANum, uint32_t reduceNum, float n,
                                                                 float nCorrectionFactor, uint32_t aStride)
{
    RegTensor<float> x;
    RegTensor<float> meanSum;
    RegTensor<float> mean;
    RegTensor<float> meanDup;
    RegTensor<float> xMeanSub;
    RegTensor<float> square;
    RegTensor<float> varSum;
    RegTensor<float> var;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    uint32_t sreg0 = reduceNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    for (uint16_t a = 0; a < currentANum; a++) {
        NormCommon::LoadRegForDtypeCallee(xInUb, x, pregLoop, static_cast<uint32_t>(a * aStride));
        Muls(meanSum, x, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregLoop);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub, x, meanDup, pregLoop);
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub, pregLoop, static_cast<uint32_t>(a * aStride));
        Mul(square, xMeanSub, xMeanSub, pregLoop);
        Muls(varSum, square, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregLoop);
        Muls(var, var, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
    }
}

// VF body of CalculateMeanVarRLessThanTwoVL (shared by
// LayerNormV3RegbaseNormNotEqualParams and LayerNormV3RegbaseTwoPassPerf).
template <typename T>
__simd_vf__ inline void LayerNormV3CalculateMeanVarRLessThanTwoVLVF(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                                    __ubuf__ float* rstdInUb,
                                                                    __ubuf__ float* xSubMeanUb, uint16_t currentANum,
                                                                    uint32_t reduceNum, float n,
                                                                    float nCorrectionFactor, uint32_t aStride)
{
    uint32_t aTail = reduceNum - VL_B32;
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> meanSum1;
    RegTensor<float> meanSum2;
    RegTensor<float> meanSum;
    RegTensor<float> mean;
    RegTensor<float> meanDup;
    RegTensor<float> xMeanSub1;
    RegTensor<float> xMeanSub2;
    RegTensor<float> square1;
    RegTensor<float> square2;
    RegTensor<float> varSum1;
    RegTensor<float> varSum2;
    RegTensor<float> varSum;
    RegTensor<float> var;

    MaskReg pregTail = UpdateMask<float>(aTail);
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    for (uint16_t a = 0; a < currentANum; a++) {
        NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, static_cast<uint32_t>(a * aStride));
        NormCommon::LoadRegForDtypeCallee(xInUb + VL_B32, x2, pregTail, static_cast<uint32_t>(a * aStride));
        Muls(meanSum1, x1, n, pregFull);
        Muls(meanSum2, x2, n, pregTail);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(meanSum1, meanSum1, meanSum2, pregTail);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum1, pregFull);
#else
        Add(meanSum, meanSum1, meanSum2, pregFull);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
#endif
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub1, x1, meanDup, pregFull);
        Sub(xMeanSub2, x2, meanDup, pregTail);
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub1, pregFull, static_cast<uint32_t>(a * aStride));
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub2, pregTail,
                                           static_cast<uint32_t>(a * aStride + VL_B32));
        Mul(square1, xMeanSub1, xMeanSub1, pregFull);
        Mul(square2, xMeanSub2, xMeanSub2, pregTail);
        Muls(varSum1, square1, n, pregFull);
        Muls(varSum2, square2, n, pregTail);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varSum1, varSum1, varSum2, pregTail);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum1, pregFull);
#else
        Add(varSum, varSum1, varSum2, pregFull);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
#endif
        Muls(var, var, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
    }
}

// VF body of CalculateMeanVarRCommon (shared by LayerNormV3RegbaseNormNotEqualParams and
// LayerNormV3RegbaseTwoPassPerf). Mean pass writes tmpUb/meanInUb, var pass reads meanInUb; the two passes are two
// braced sections of one VF body so their data dependency stays inside a single sub-task.
template <typename T, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void LayerNormV3CalculateMeanVarRCommonVF(
    __ubuf__ T* xInUb, __ubuf__ float* meanInUb, __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
    __ubuf__ float* tmpUb, uint16_t currentANum, uint32_t reduceNum, float n, float nCorrectionFactor, uint32_t aStride,
    uint32_t binaryAddQuotient, uint16_t binaryAddQuotientLoop, uint32_t lastBinaryAddNum, uint32_t lastBinaryAddNumTmp,
    uint32_t lastBinaryAddNumAlign, uint32_t binaryAddRemainder, uint16_t binaryAddRemainderCeilLoop,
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

        for (uint16_t a = 0; a < currentANum; a++) {
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregFull);
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), mean, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
#else
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
#endif
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), mean,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregLast);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        }
    }
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> mean;
        RegTensor<float> xMeanSub1;
        RegTensor<float> xMeanSub2;
        RegTensor<float> square1;
        RegTensor<float> square2;
        RegTensor<float> varSum;
        RegTensor<float> var;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t a = 0; a < currentANum; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanInUb + a);
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregFull);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub1, pregFull,
                                                   static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddQuotient, xMeanSub2, pregFull,
                                                   static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregFull);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregFull);
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), var, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregLoop);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32, xMeanSub1,
                                                   pregFull, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                NormCommon::StoreRegForDtypeCallee(
                    xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, xMeanSub2, pregLoop,
                    static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregLoop);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(square1, square1, square2, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, square1, pregFull);
#else
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
#endif
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), var,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddRemainderCeilLoop * VL_B32, xMeanSub1,
                                                   pregFull, static_cast<uint32_t>(r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Muls(square1, square1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, square1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), var,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNumTmp);
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregLast);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
    }
}

// ======================= layer_norm_v3_norm_not_equal_params.h =======================

// VF body of LayerNormV3RegbaseNormNotEqualParams::CalculateRstdVF.
template <bool IS_OUT_RSTD>
__simd_vf__ inline void LayerNormV3NormNotEqualCalculateRstdVF(__ubuf__ float* rstdOutUb, __ubuf__ float* tmpUb,
                                                               uint16_t currentANum, float epsilon)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> varReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop;

    for (uint16_t a = 0; a < aLoop; a++) {
        LoadAlign<float, LoadDist::DIST_NORM>(varReg, rstdOutUb + static_cast<uint32_t>(a * VL_B32));
        pregLoop = UpdateMask<float>(sreg);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(varReg, rstdReg, pregLoop, epsilon);
        if constexpr (!IS_OUT_RSTD) {
            // variance stays in rstdOutUb for output, compute rstd to tmpUb
            StoreAlign<float, StoreDist::DIST_NORM>(tmpUb + static_cast<uint32_t>(a * VL_B32), rstdReg, pregLoop);
        } else {
            // compute rstd in-place to rstdOutUb for output
            StoreAlign<float, StoreDist::DIST_NORM>(rstdOutUb + static_cast<uint32_t>(a * VL_B32), rstdReg, pregLoop);
        }
    }
}

// VF body of CalculateNormalizeVF (shared by LayerNormV3RegbaseNormNotEqualParams and
// LayerNormV3RegbaseTwoPassPerf).
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV3CalculateNormalizeVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
                                                        __ubuf__ U* gammaInUb, __ubuf__ T* yOutUb,
                                                        __ubuf__ float* rstdOutUb, uint16_t currentANum,
                                                        uint32_t reduceNum, uint32_t aStride)
{
    uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
    uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
    uint16_t remainderLoop = currentANum - remainderA;
    __ubuf__ float* rstdOutUbPair = rstdOutUb + 1;
    __ubuf__ float* rstdOutUbRemainder = rstdOutUb + remainderA;

    RegTensor<float> beta;
    RegTensor<float> gamma;

    RegTensor<float> x1;
    RegTensor<float> y1;
    RegTensor<float> rsqrt1;
    RegTensor<float> x2;
    RegTensor<float> y2;
    RegTensor<float> rsqrt2;
    RegTensor<float> xRemainder;
    RegTensor<float> yRemainder;
    RegTensor<float> rsqrtRemainder;

    MaskReg pregLoop;

    for (uint16_t a = 0; a < static_cast<uint16_t>(currentANum / static_cast<uint16_t>(NUM_TWO)); a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + static_cast<uint32_t>(a * NUM_TWO));
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + static_cast<uint32_t>(a * NUM_TWO));
        uint32_t sreg0 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg0);
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb, x1, pregLoop,
                                              static_cast<uint32_t>(r * VL_B32 + a * NUM_TWO * aStride));
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb + aStride, x2, pregLoop,
                                              static_cast<uint32_t>(r * VL_B32 + a * NUM_TWO * aStride));
            Mul(y1, x1, rsqrt1, pregLoop);
            Mul(y2, x2, rsqrt2, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(gammaInUb, gamma, pregLoop, static_cast<uint32_t>(r * VL_B32));
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(betaInUb, beta, pregLoop, static_cast<uint32_t>(r * VL_B32));
            }
            if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                MulDstAdd(y1, gamma, beta, pregLoop);
                MulDstAdd(y2, gamma, beta, pregLoop);
            } else {
                if constexpr (HAS_GAMMA_FLAG) {
                    Mul(y1, y1, gamma, pregLoop);
                    Mul(y2, y2, gamma, pregLoop);
                }
                if constexpr (HAS_BETA_FLAG) {
                    Add(y1, y1, beta, pregLoop);
                    Add(y2, y2, beta, pregLoop);
                }
            }
            NormCommon::StoreRegForDtypeCallee(yOutUb, y1, pregLoop,
                                               static_cast<uint32_t>(r * VL_B32 + a * NUM_TWO * aStride));
            NormCommon::StoreRegForDtypeCallee(yOutUb + aStride, y2, pregLoop,
                                               static_cast<uint32_t>(r * VL_B32 + a * NUM_TWO * aStride));
        }
    }
    for (uint16_t a = 0; a < remainderLoop; a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
        uint32_t sreg1 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg1);
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop,
                                              static_cast<uint32_t>(r * VL_B32));
            Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(gammaInUb, gamma, pregLoop, static_cast<uint32_t>(r * VL_B32));
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(betaInUb, beta, pregLoop, static_cast<uint32_t>(r * VL_B32));
            }
            if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                MulDstAdd(yRemainder, gamma, beta, pregLoop);
            } else {
                if constexpr (HAS_GAMMA_FLAG) {
                    Mul(yRemainder, yRemainder, gamma, pregLoop);
                }
                if constexpr (HAS_BETA_FLAG) {
                    Add(yRemainder, yRemainder, beta, pregLoop);
                }
            }
            NormCommon::StoreRegForDtypeCallee(yOutUb + aStride * remainderA, yRemainder, pregLoop,
                                               static_cast<uint32_t>(r * VL_B32));
        }
    }
}

// VF body of LayerNormV3RegbaseNormNotEqualParams::CalculateNormalizeVFFullB. The three segments (first /
// second / third, disjoint y regions) are braced sections of one VF body; baseOffset
// (GetBlockIdx() dependent) is evaluated by the wrapper and passed in.
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV3CalculateNormalizeVFFullBVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
                                                               __ubuf__ U* gammaInUb, __ubuf__ T* yOutUb,
                                                               __ubuf__ float* rstdOutUb, uint16_t currentANum,
                                                               int64_t aOffset, uint32_t reduceNum, uint32_t aStride,
                                                               uint32_t gammaBetaStride, uint32_t b,
                                                               uint32_t baseOffset)
{
    uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;

    uint32_t firstStart = baseOffset % b;
    uint32_t firstEnd = b - firstStart < currentANum ? b - firstStart : currentANum;
    uint32_t firstRemainderA = firstEnd / NUM_TWO * NUM_TWO;
    uint16_t firstRemainderLoop = firstEnd - firstRemainderA;
    uint16_t secondLoopNum = (currentANum - firstEnd) / b;
    uint32_t secondRemainderA = b / NUM_TWO * NUM_TWO;
    uint16_t secondRemainderLoop = b - secondRemainderA;
    uint32_t thirdEnd = (currentANum - firstEnd) % b;
    uint32_t thirdRemainderA = thirdEnd / NUM_TWO * NUM_TWO;
    uint16_t thirdRemainderLoop = thirdEnd - thirdRemainderA;

    uint32_t numColAlignTwo = NUM_TWO * aStride;
    uint32_t numColAlignTwoGamma = NUM_TWO * gammaBetaStride;
    uint32_t numColAlignTwoSecond = b * aStride;

    __ubuf__ float* rstdOutUbPair = rstdOutUb + 1;
    __ubuf__ float* rstdOutUbRemainder = rstdOutUb + firstRemainderA;
    __ubuf__ float* rstdOutUbSecondRemainder = rstdOutUb + firstEnd;
    __ubuf__ float* rstdOutUbThirdRemainder = rstdOutUb + firstEnd + b * secondLoopNum + thirdRemainderA;

    __ubuf__ U* gammaInUbOne = gammaInUb + firstStart * gammaBetaStride;
    __ubuf__ U* gammaInUbTwo = gammaInUb + (firstStart + 1) * gammaBetaStride;
    __ubuf__ U* betaInUbOne = betaInUb + firstStart * gammaBetaStride;
    __ubuf__ U* betaInUbTwo = betaInUb + (firstStart + 1) * gammaBetaStride;

    uint16_t firstPairLoopNum = firstEnd / NUM_TWO;
    uint16_t bPairLoopNum = b / NUM_TWO;
    uint16_t thirdPairLoopNum = thirdEnd / NUM_TWO;

    __ubuf__ float* xSubMeanUbNext = xSubMeanUb + aStride;
    __ubuf__ T* yOutUbNext = yOutUb + aStride;
    __ubuf__ float* xSubMeanUbFirstRem = xSubMeanUb + firstRemainderA * aStride;
    __ubuf__ T* yOutUbFirstRem = yOutUb + aStride * firstRemainderA;
    __ubuf__ U* gammaInUbFirstRem = gammaInUb + (firstStart + firstRemainderA) * gammaBetaStride;
    __ubuf__ U* betaInUbFirstRem = betaInUb + (firstStart + firstRemainderA) * gammaBetaStride;

    __ubuf__ float* xSubMeanUbFirstEnd = xSubMeanUb + firstEnd * aStride;
    __ubuf__ float* xSubMeanUbFirstEndNext = xSubMeanUb + aStride + firstEnd * aStride;
    __ubuf__ T* yOutUbFirstEnd = yOutUb + firstEnd * aStride;
    __ubuf__ T* yOutUbFirstEndNext = yOutUb + aStride + firstEnd * aStride;
    __ubuf__ float* xSubMeanUbSecondRem = xSubMeanUb + (firstEnd + secondRemainderA) * aStride;
    __ubuf__ T* yOutUbSecondRem = yOutUb + (firstEnd + secondRemainderA) * aStride;
    __ubuf__ U* gammaInUbNext = gammaInUb + gammaBetaStride;
    __ubuf__ U* betaInUbNext = betaInUb + gammaBetaStride;
    __ubuf__ U* gammaInUbSecondRem = gammaInUb + secondRemainderA * gammaBetaStride;
    __ubuf__ U* betaInUbSecondRem = betaInUb + secondRemainderA * gammaBetaStride;

    __ubuf__ float* xSubMeanUbThird = xSubMeanUb + (firstEnd + b * secondLoopNum) * aStride;
    __ubuf__ float* xSubMeanUbThirdNext = xSubMeanUb + (firstEnd + b * secondLoopNum + 1) * aStride;
    __ubuf__ T* yOutUbThird = yOutUb + (firstEnd + b * secondLoopNum) * aStride;
    __ubuf__ T* yOutUbThirdNext = yOutUb + (firstEnd + b * secondLoopNum + 1) * aStride;
    __ubuf__ float* xSubMeanUbThirdRem = xSubMeanUb + (firstEnd + b * secondLoopNum + thirdRemainderA) * aStride;
    __ubuf__ T* yOutUbThirdRem = yOutUb + (firstEnd + b * secondLoopNum + thirdRemainderA) * aStride;
    __ubuf__ U* gammaInUbThirdRem = gammaInUb + thirdRemainderA * gammaBetaStride;
    __ubuf__ U* betaInUbThirdRem = betaInUb + thirdRemainderA * gammaBetaStride;

    {
        RegTensor<float> beta1;
        RegTensor<float> gamma1;
        RegTensor<float> beta2;
        RegTensor<float> gamma2;

        RegTensor<float> x1;
        RegTensor<float> y1;
        RegTensor<float> rsqrt1;
        RegTensor<float> x2;
        RegTensor<float> y2;
        RegTensor<float> rsqrt2;
        RegTensor<float> xRemainder;
        RegTensor<float> yRemainder;
        RegTensor<float> gammaRemainder;
        RegTensor<float> betaRemainder;
        RegTensor<float> rsqrtRemainder;

        MaskReg pregLoop;

        for (uint16_t a = 0; a < firstPairLoopNum; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + static_cast<uint32_t>(a * NUM_TWO));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + static_cast<uint32_t>(a * NUM_TWO));
            uint32_t sreg0 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg0);
                AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(a, numColAlignTwo, r, VL_B32);
                AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(a, numColAlignTwoGamma, r, VL_B32);
                AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(a, numColAlignTwo, r, VL_B32);
                LoadTensorForDtypeTIn<float>(xSubMeanUb, x1, pregLoop, xRegAddr);
                LoadTensorForDtypeTIn<float>(xSubMeanUbNext, x2, pregLoop, xRegAddr);
                Mul(y1, x1, rsqrt1, pregLoop);
                Mul(y2, x2, rsqrt2, pregLoop);
                if constexpr (HAS_GAMMA_FLAG) {
                    LoadTensorForDtypeTIn<U>(gammaInUbOne, gamma1, pregLoop, gammaRegAddr);
                    LoadTensorForDtypeTIn<U>(gammaInUbTwo, gamma2, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_BETA_FLAG) {
                    LoadTensorForDtypeTIn<U>(betaInUbOne, beta1, pregLoop, gammaRegAddr);
                    LoadTensorForDtypeTIn<U>(betaInUbTwo, beta2, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                    MulDstAdd(y1, gamma1, beta1, pregLoop);
                    MulDstAdd(y2, gamma2, beta2, pregLoop);
                } else {
                    if constexpr (HAS_GAMMA_FLAG) {
                        Mul(y1, y1, gamma1, pregLoop);
                        Mul(y2, y2, gamma2, pregLoop);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        Add(y1, y1, beta1, pregLoop);
                        Add(y2, y2, beta2, pregLoop);
                    }
                }
                StoreTensorForDtypeTOut<T>(yOutUb, y1, pregLoop, yRegAddr);
                StoreTensorForDtypeTOut<T>(yOutUbNext, y2, pregLoop, yRegAddr);
            }
        }
        for (uint16_t a = 0; a < firstRemainderLoop; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
            uint32_t sreg0 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg0);
                AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(r, VL_B32);
                AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(r, VL_B32);
                AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(r, VL_B32);
                LoadTensorForDtypeTIn<float>(xSubMeanUbFirstRem, xRemainder, pregLoop, xRegAddr);
                Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                if constexpr (HAS_GAMMA_FLAG) {
                    LoadTensorForDtypeTIn<U>(gammaInUbFirstRem, gammaRemainder, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_BETA_FLAG) {
                    LoadTensorForDtypeTIn<U>(betaInUbFirstRem, betaRemainder, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                    MulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                } else {
                    if constexpr (HAS_GAMMA_FLAG) {
                        Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                    }
                }
                StoreTensorForDtypeTOut<T>(yOutUbFirstRem, yRemainder, pregLoop, yRegAddr);
            }
        }
    }

    {
        RegTensor<float> beta1;
        RegTensor<float> gamma1;
        RegTensor<float> beta2;
        RegTensor<float> gamma2;

        RegTensor<float> x1;
        RegTensor<float> y1;
        RegTensor<float> rsqrt1;
        RegTensor<float> x2;
        RegTensor<float> y2;
        RegTensor<float> rsqrt2;
        RegTensor<float> xRemainder;
        RegTensor<float> yRemainder;
        RegTensor<float> gammaRemainder;
        RegTensor<float> betaRemainder;
        RegTensor<float> rsqrtRemainder;

        MaskReg pregLoop;

        for (uint16_t loop = 0; loop < secondLoopNum; loop++) {
            for (uint16_t a = 0; a < bPairLoopNum; a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(
                    rsqrt1, rstdOutUb + static_cast<uint32_t>(firstEnd + b * loop + a * NUM_TWO));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(
                    rsqrt2, rstdOutUbPair + static_cast<uint32_t>(firstEnd + b * loop + a * NUM_TWO));
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(loop, numColAlignTwoSecond, a,
                                                                                        numColAlignTwo, r, VL_B32);
                    AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(a, numColAlignTwoGamma, r,
                                                                                        VL_B32);
                    AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(loop, numColAlignTwoSecond, a,
                                                                                    numColAlignTwo, r, VL_B32);
                    LoadTensorForDtypeTIn<float>(xSubMeanUbFirstEnd, x1, pregLoop, xRegAddr);
                    LoadTensorForDtypeTIn<float>(xSubMeanUbFirstEndNext, x2, pregLoop, xRegAddr);
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (HAS_GAMMA_FLAG) {
                        LoadTensorForDtypeTIn<U>(gammaInUb, gamma1, pregLoop, gammaRegAddr);
                        LoadTensorForDtypeTIn<U>(gammaInUbNext, gamma2, pregLoop, gammaRegAddr);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        LoadTensorForDtypeTIn<U>(betaInUb, beta1, pregLoop, gammaRegAddr);
                        LoadTensorForDtypeTIn<U>(betaInUbNext, beta2, pregLoop, gammaRegAddr);
                    }
                    if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                        MulDstAdd(y1, gamma1, beta1, pregLoop);
                        MulDstAdd(y2, gamma2, beta2, pregLoop);
                    } else {
                        if constexpr (HAS_GAMMA_FLAG) {
                            Mul(y1, y1, gamma1, pregLoop);
                            Mul(y2, y2, gamma2, pregLoop);
                        }
                        if constexpr (HAS_BETA_FLAG) {
                            Add(y1, y1, beta1, pregLoop);
                            Add(y2, y2, beta2, pregLoop);
                        }
                    }
                    StoreTensorForDtypeTOut<T>(yOutUbFirstEnd, y1, pregLoop, yRegAddr);
                    StoreTensorForDtypeTOut<T>(yOutUbFirstEndNext, y2, pregLoop, yRegAddr);
                }
            }
            for (uint16_t a = 0; a < secondRemainderLoop; a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder,
                                                         rstdOutUbSecondRemainder + b * loop + secondRemainderA);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(loop, numColAlignTwoSecond, 0,
                                                                                        0, r, VL_B32);
                    AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(r, VL_B32);
                    AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(loop, numColAlignTwoSecond, 0, 0, r,
                                                                                    VL_B32);
                    LoadTensorForDtypeTIn<float>(xSubMeanUbSecondRem, xRemainder, pregLoop, xRegAddr);
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (HAS_GAMMA_FLAG) {
                        LoadTensorForDtypeTIn<U>(gammaInUbSecondRem, gammaRemainder, pregLoop, gammaRegAddr);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        LoadTensorForDtypeTIn<U>(betaInUbSecondRem, betaRemainder, pregLoop, gammaRegAddr);
                    }
                    if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                        MulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                    } else {
                        if constexpr (HAS_GAMMA_FLAG) {
                            Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                        }
                        if constexpr (HAS_BETA_FLAG) {
                            Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                        }
                    }
                    StoreTensorForDtypeTOut<T>(yOutUbSecondRem, yRemainder, pregLoop, yRegAddr);
                }
            }
        }
    }

    {
        RegTensor<float> beta1;
        RegTensor<float> gamma1;
        RegTensor<float> beta2;
        RegTensor<float> gamma2;

        RegTensor<float> x1;
        RegTensor<float> y1;
        RegTensor<float> rsqrt1;
        RegTensor<float> x2;
        RegTensor<float> y2;
        RegTensor<float> rsqrt2;
        RegTensor<float> xRemainder;
        RegTensor<float> yRemainder;
        RegTensor<float> gammaRemainder;
        RegTensor<float> betaRemainder;
        RegTensor<float> rsqrtRemainder;

        MaskReg pregLoop;

        for (uint16_t a = 0; a < thirdPairLoopNum; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(
                rsqrt1, rstdOutUb + static_cast<uint32_t>(firstEnd + b * secondLoopNum + a * NUM_TWO));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(
                rsqrt2, rstdOutUbPair + static_cast<uint32_t>(firstEnd + b * secondLoopNum + a * NUM_TWO));
            uint32_t sreg0 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg0);
                AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(a, numColAlignTwo, r, VL_B32);
                AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(a, numColAlignTwoGamma, r, VL_B32);
                AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(a, numColAlignTwo, r, VL_B32);
                LoadTensorForDtypeTIn<float>(xSubMeanUbThird, x1, pregLoop, xRegAddr);
                LoadTensorForDtypeTIn<float>(xSubMeanUbThirdNext, x2, pregLoop, xRegAddr);
                Mul(y1, x1, rsqrt1, pregLoop);
                Mul(y2, x2, rsqrt2, pregLoop);
                if constexpr (HAS_GAMMA_FLAG) {
                    LoadTensorForDtypeTIn<U>(gammaInUb, gamma1, pregLoop, gammaRegAddr);
                    LoadTensorForDtypeTIn<U>(gammaInUbNext, gamma2, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_BETA_FLAG) {
                    LoadTensorForDtypeTIn<U>(betaInUb, beta1, pregLoop, gammaRegAddr);
                    LoadTensorForDtypeTIn<U>(betaInUbNext, beta2, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                    MulDstAdd(y1, gamma1, beta1, pregLoop);
                    MulDstAdd(y2, gamma2, beta2, pregLoop);
                } else {
                    if constexpr (HAS_GAMMA_FLAG) {
                        Mul(y1, y1, gamma1, pregLoop);
                        Mul(y2, y2, gamma2, pregLoop);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        Add(y1, y1, beta1, pregLoop);
                        Add(y2, y2, beta2, pregLoop);
                    }
                }
                StoreTensorForDtypeTOut<T>(yOutUbThird, y1, pregLoop, yRegAddr);
                StoreTensorForDtypeTOut<T>(yOutUbThirdNext, y2, pregLoop, yRegAddr);
            }
        }
        for (uint16_t a = 0; a < thirdRemainderLoop; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbThirdRemainder);
            uint32_t sreg0 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg0);
                AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(r, VL_B32);
                AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(r, VL_B32);
                AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(r, VL_B32);
                LoadTensorForDtypeTIn<float>(xSubMeanUbThirdRem, xRemainder, pregLoop, xRegAddr);
                Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                if constexpr (HAS_GAMMA_FLAG) {
                    LoadTensorForDtypeTIn<U>(gammaInUbThirdRem, gammaRemainder, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_BETA_FLAG) {
                    LoadTensorForDtypeTIn<U>(betaInUbThirdRem, betaRemainder, pregLoop, gammaRegAddr);
                }
                if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                    MulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                } else {
                    if constexpr (HAS_GAMMA_FLAG) {
                        Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                    }
                    if constexpr (HAS_BETA_FLAG) {
                        Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                    }
                }
                StoreTensorForDtypeTOut<T>(yOutUbThirdRem, yRemainder, pregLoop, yRegAddr);
            }
        }
    }
}

// VF body of LayerNormV3RegbaseNormNotEqualParams::CalculateNormalizeVFNotFullB.
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV3CalculateNormalizeVFNotFullBVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
                                                                  __ubuf__ U* gammaInUb, __ubuf__ T* yOutUb,
                                                                  __ubuf__ float* rstdOutUb, uint16_t currentANum,
                                                                  uint32_t reduceNum, uint32_t aStride,
                                                                  uint32_t gammaBetaStride)
{
    uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
    uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
    uint16_t remainderLoop = currentANum - remainderA;
    __ubuf__ float* rstdOutUbPair = rstdOutUb + 1;
    __ubuf__ float* rstdOutUbRemainder = rstdOutUb + remainderA;

    uint32_t numColAlignTwo = NUM_TWO * aStride;
    uint32_t numColAlignTwoGamma = NUM_TWO * gammaBetaStride;

    uint16_t pairLoopNum = currentANum / static_cast<uint16_t>(NUM_TWO);

    __ubuf__ float* xSubMeanUbNext = xSubMeanUb + aStride;
    __ubuf__ T* yOutUbNext = yOutUb + aStride;
    __ubuf__ U* gammaInUbNext = gammaInUb + gammaBetaStride;
    __ubuf__ U* betaInUbNext = betaInUb + gammaBetaStride;

    __ubuf__ float* xSubMeanUbRem = xSubMeanUb + remainderA * aStride;
    __ubuf__ T* yOutUbRem = yOutUb + aStride * remainderA;
    __ubuf__ U* gammaInUbRem = gammaInUb + remainderA * gammaBetaStride;
    __ubuf__ U* betaInUbRem = betaInUb + remainderA * gammaBetaStride;

    RegTensor<float> beta1;
    RegTensor<float> gamma1;
    RegTensor<float> beta2;
    RegTensor<float> gamma2;

    RegTensor<float> x1;
    RegTensor<float> y1;
    RegTensor<float> rsqrt1;
    RegTensor<float> x2;
    RegTensor<float> y2;
    RegTensor<float> rsqrt2;
    RegTensor<float> xRemainder;
    RegTensor<float> yRemainder;
    RegTensor<float> gammaRemainder;
    RegTensor<float> betaRemainder;
    RegTensor<float> rsqrtRemainder;

    MaskReg pregLoop;

    for (uint16_t a = 0; a < pairLoopNum; a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + static_cast<uint32_t>(a * NUM_TWO));
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + static_cast<uint32_t>(a * NUM_TWO));
        uint32_t sreg0 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(a, numColAlignTwo, r, VL_B32);
            AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(a, numColAlignTwoGamma, r, VL_B32);
            AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(a, numColAlignTwo, r, VL_B32);
            LoadTensorForDtypeTIn<float>(xSubMeanUb, x1, pregLoop, xRegAddr);
            LoadTensorForDtypeTIn<float>(xSubMeanUbNext, x2, pregLoop, xRegAddr);
            Mul(y1, x1, rsqrt1, pregLoop);
            Mul(y2, x2, rsqrt2, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                LoadTensorForDtypeTIn<U>(gammaInUb, gamma1, pregLoop, gammaRegAddr);
                LoadTensorForDtypeTIn<U>(gammaInUbNext, gamma2, pregLoop, gammaRegAddr);
            }
            if constexpr (HAS_BETA_FLAG) {
                LoadTensorForDtypeTIn<U>(betaInUb, beta1, pregLoop, gammaRegAddr);
                LoadTensorForDtypeTIn<U>(betaInUbNext, beta2, pregLoop, gammaRegAddr);
            }
            if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                MulDstAdd(y1, gamma1, beta1, pregLoop);
                MulDstAdd(y2, gamma2, beta2, pregLoop);
            } else {
                if constexpr (HAS_GAMMA_FLAG) {
                    Mul(y1, y1, gamma1, pregLoop);
                    Mul(y2, y2, gamma2, pregLoop);
                }
                if constexpr (HAS_BETA_FLAG) {
                    Add(y1, y1, beta1, pregLoop);
                    Add(y2, y2, beta2, pregLoop);
                }
            }
            StoreTensorForDtypeTOut<T>(yOutUb, y1, pregLoop, yRegAddr);
            StoreTensorForDtypeTOut<T>(yOutUbNext, y2, pregLoop, yRegAddr);
        }
    }
    for (uint16_t a = 0; a < remainderLoop; a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
        uint32_t sreg0 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<float>(r, VL_B32);
            AscendC::Reg::AddrReg gammaRegAddr = AscendC::Reg::CreateAddrReg<U>(r, VL_B32);
            AscendC::Reg::AddrReg yRegAddr = AscendC::Reg::CreateAddrReg<T>(r, VL_B32);
            LoadTensorForDtypeTIn<float>(xSubMeanUbRem, xRemainder, pregLoop, xRegAddr);
            Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                LoadTensorForDtypeTIn<U>(gammaInUbRem, gammaRemainder, pregLoop, gammaRegAddr);
            }
            if constexpr (HAS_BETA_FLAG) {
                LoadTensorForDtypeTIn<U>(betaInUbRem, betaRemainder, pregLoop, gammaRegAddr);
            }
            if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
                MulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
            } else {
                if constexpr (HAS_GAMMA_FLAG) {
                    Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                }
                if constexpr (HAS_BETA_FLAG) {
                    Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                }
            }
            StoreTensorForDtypeTOut<T>(yOutUbRem, yRemainder, pregLoop, yRegAddr);
        }
    }
}

// VF body of CastMeanRstd (shared by LayerNormV3RegbaseNormNotEqualParams and
// LayerNormV3RegbaseTwoPassPerf).
template <typename M>
__simd_vf__ inline void LayerNormV3CastMeanRstdVF(__ubuf__ float* meanInAddr, __ubuf__ float* rstdInAddr,
                                                  __ubuf__ M* meanOutAddr, __ubuf__ M* rstdOutAddr, int64_t currentANum)
{
    uint32_t castCount = static_cast<uint32_t>(currentANum);
    uint16_t castLoops = static_cast<uint32_t>((castCount + VL_B32 - 1) / VL_B32);
    RegTensor<float> input_mean;
    RegTensor<float> input_rstd;
    RegTensor<M> output_mean;
    RegTensor<M> output_rstd;
    Reg::MaskReg pregLoop;
    for (uint16_t i = 0; i < castLoops; i++) {
        pregLoop = Reg::UpdateMask<float>(castCount);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_mean, meanInAddr + VL_B32 * i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_rstd, rstdInAddr + VL_B32 * i);
        Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
        Cast<M, float, castTraitB322B16>(output_rstd, input_rstd, pregLoop);
        StoreAlign<M, StoreDist::DIST_PACK_B32>((__ubuf__ M*)meanOutAddr + static_cast<uint32_t>(i * VL_B16),
                                                output_mean, pregLoop);
        StoreAlign<M, StoreDist::DIST_PACK_B32>((__ubuf__ M*)rstdOutAddr + static_cast<uint32_t>(i * VL_B16),
                                                output_rstd, pregLoop);
    }
}

// ======================= layer_norm_v3_welford_multi_reduce.h =======================

// VF body of the two identical rstd-computation blocks of
// LayerNormV3WelfordMultiReduce::NormalizeCutR1 (IsOutRstd / non-IsOutRstd branches).
__simd_vf__ inline void LayerNormV3ComputeRstdBrcVF(__ubuf__ float* varAddr, __ubuf__ float* rstdAddr, float epsilon)
{
    RegTensor<float> varReg;
    RegTensor<float> rstdRegTmp;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(varReg, varAddr);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdRegTmp, pregAll, epsilon);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, rstdRegTmp, pregOne);
}

// VF body of the main-loop block of LayerNormV3WelfordMultiReduce::NormalizeCutR1VF.
template <typename T, typename U>
__simd_vf__ inline void LayerNormV3NormalizeCutR1MainVF(__ubuf__ T* xAddr, __ubuf__ T* yOutAddr,
                                                        __ubuf__ U* gammaPackedAddr, __ubuf__ U* betaPackedAddr,
                                                        __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr,
                                                        uint32_t packedLen, int64_t mainLoops)
{
    RegTensor<float> meanReg;
    RegTensor<float> rstdReg;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    MaskReg pregFull;

    LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);

    uint32_t fullSreg = packedLen;
    pregFull = UpdateMask<float>(fullSreg);
    LoadTensorForDtype<U>(gamma, gammaPackedAddr, pregFull, 0);
    LoadTensorForDtype<U>(beta, betaPackedAddr, pregFull, 0);

    for (uint16_t outerIdx = 0; outerIdx < static_cast<uint16_t>(mainLoops); outerIdx++) {
        LoadTensorForDtype<T>(xReg, xAddr, pregFull, outerIdx * packedLen);
        Sub(yReg, xReg, meanReg, pregFull);
        Mul(yReg, yReg, rstdReg, pregFull);
        Mul(yReg, yReg, gamma, pregFull);
        Add(yReg, yReg, beta, pregFull);
        StoreTensorForDtype<T>(yOutAddr, yReg, pregFull, outerIdx * packedLen);
    }
}

// VF body of the tail block of LayerNormV3WelfordMultiReduce::NormalizeCutR1VF.
template <typename T, typename U>
__simd_vf__ inline void LayerNormV3NormalizeCutR1TailVF(__ubuf__ T* xAddr, __ubuf__ T* yOutAddr,
                                                        __ubuf__ U* gammaPackedAddr, __ubuf__ U* betaPackedAddr,
                                                        __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr,
                                                        uint32_t tailLen, int64_t tailStart, int64_t r0Aligned)
{
    RegTensor<float> meanReg;
    RegTensor<float> rstdReg;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    MaskReg pregTail;

    LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);

    uint32_t fullSreg = tailLen;
    pregTail = UpdateMask<float>(fullSreg);
    LoadTensorForDtype<U>(gamma, gammaPackedAddr, pregTail, 0);
    LoadTensorForDtype<U>(beta, betaPackedAddr, pregTail, 0);

    LoadTensorForDtype<T>(xReg, xAddr, pregTail, tailStart * r0Aligned);
    Sub(yReg, xReg, meanReg, pregTail);
    Mul(yReg, yReg, rstdReg, pregTail);
    Mul(yReg, yReg, gamma, pregTail);
    Add(yReg, yReg, beta, pregTail);
    StoreTensorForDtype<T>(yOutAddr, yReg, pregTail, tailStart * r0Aligned);
}

// VF body of LayerNormV3WelfordMultiReduce::NormalizeCutR1VFSingle.
template <typename T, typename U>
__simd_vf__ inline void LayerNormV3NormalizeCutR1SingleVF(__ubuf__ T* xAddr, __ubuf__ T* yOutAddr,
                                                          __ubuf__ U* gammaAddr, __ubuf__ U* betaAddr,
                                                          __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr,
                                                          uint32_t r0Num, uint16_t loopCount, int64_t curR1,
                                                          int64_t r0Aligned)
{
    RegTensor<float> meanReg;
    RegTensor<float> rstdReg;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    MaskReg pregLoop;

    LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);

    uint32_t sreg = r0Num;
    for (uint16_t r = 0; r < loopCount; r++) {
        pregLoop = UpdateMask<float>(sreg);

        LoadTensorForDtype<U>(gamma, gammaAddr, pregLoop, static_cast<uint32_t>(r * VL_B32));
        LoadTensorForDtype<U>(beta, betaAddr, pregLoop, static_cast<uint32_t>(r * VL_B32));

        for (uint16_t r1Inner = 0; r1Inner < static_cast<uint16_t>(curR1); r1Inner++) {
            // Load x
            LoadTensorForDtype<T>(xReg, xAddr, pregLoop, static_cast<uint32_t>(r1Inner * r0Aligned + r * VL_B32));

            // y = (x - mean) * rstd * gamma + beta
            Sub(yReg, xReg, meanReg, pregLoop);
            Mul(yReg, yReg, rstdReg, pregLoop);
            Mul(yReg, yReg, gamma, pregLoop);
            Add(yReg, yReg, beta, pregLoop);

            // Store y
            StoreTensorForDtype<T>(yOutAddr, yReg, pregLoop, static_cast<uint32_t>(r1Inner * r0Aligned + r * VL_B32));
        }
    }
}

#endif // LAYER_NORM_V3_VF_H
