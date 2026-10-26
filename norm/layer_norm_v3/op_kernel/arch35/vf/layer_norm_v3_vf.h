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
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>((batchMeanOutAddr + i * vlMean), output_mean, pregLoop);
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>((batchLastoutOutAddr + i * vlMean), output_lastout, pregLoop);
    }
}

// ======================= layer_norm_v3_no_reduce.h =======================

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
        NormCommon::LoadRegForDtypeCallee(xInUb, x, pregLoop, (a * aStride));
        Muls(meanSum, x, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregLoop);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub, x, meanDup, pregLoop);
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub, pregLoop, (a * aStride));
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
        NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, (a * aStride));
        NormCommon::LoadRegForDtypeCallee(xInUb + VL_B32, x2, pregTail, (a * aStride));
        Muls(meanSum1, x1, n, pregFull);
        Muls(meanSum2, x2, n, pregTail);
        NormCommon::AddMergeReduceReg(mean, meanSum1, meanSum, meanSum2, pregTail, pregFull);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub1, x1, meanDup, pregFull);
        Sub(xMeanSub2, x2, meanDup, pregTail);
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub1, pregFull, (a * aStride));
        NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub2, pregTail, (a * aStride + VL_B32));
        Mul(square1, xMeanSub1, xMeanSub1, pregFull);
        Mul(square2, xMeanSub2, xMeanSub2, pregTail);
        Muls(varSum1, square1, n, pregFull);
        Muls(varSum2, square2, n, pregTail);
        NormCommon::AddMergeReduceReg(var, varSum1, varSum, varSum2, pregTail, pregFull);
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
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull, (r * VL_B32 + a * aStride));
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
                                                  (r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, (r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregLoop);
                NormCommon::AddMergeReduceReg(mean, x1, meanSum, x2, pregLoop, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  (r * VL_B32 + a * aStride));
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
                NormCommon::ShlMergeAddReg(x1, x1, x2, pregLast, pregFull);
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
                NormCommon::LoadRegForDtypeCallee(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddQuotient, x2, pregFull, (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregFull);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb, xMeanSub1, pregFull, (r * VL_B32 + a * aStride));
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddQuotient, xMeanSub2, pregFull,
                                                   (r * VL_B32 + a * aStride));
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
                                                  (r * VL_B32 + a * aStride));
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2,
                                                  pregLoop, (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregLoop);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32, xMeanSub1,
                                                   pregFull, (r * VL_B32 + a * aStride));
                NormCommon::StoreRegForDtypeCallee(
                    xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, xMeanSub2, pregLoop,
                    (r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregLoop);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregLoop);
                NormCommon::AddMergeReduceReg(var, square1, varSum, square2, pregLoop, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), var,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommon::LoadRegForDtypeCallee(xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                                                  (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                NormCommon::StoreRegForDtypeCallee(xSubMeanUb + binaryAddRemainderCeilLoop * VL_B32, xMeanSub1,
                                                   pregFull, (r * VL_B32 + a * aStride));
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
                NormCommon::ShlMergeAddReg(x1, x1, x2, pregLast, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
    }
}

// ======================= layer_norm_v3_norm_not_equal_params.h =======================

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
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
        uint32_t sreg0 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg0);
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
            Mul(y1, x1, rsqrt1, pregLoop);
            Mul(y2, x2, rsqrt2, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(gammaInUb, gamma, pregLoop, (r * VL_B32));
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(betaInUb, beta, pregLoop, (r * VL_B32));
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
            NormCommon::StoreRegForDtypeCallee(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
            NormCommon::StoreRegForDtypeCallee(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
        }
    }
    for (uint16_t a = 0; a < remainderLoop; a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
        uint32_t sreg1 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg1);
            NormCommon::LoadRegForDtypeCallee(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop, (r * VL_B32));
            Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(gammaInUb, gamma, pregLoop, (r * VL_B32));
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommon::LoadRegForDtypeCallee(betaInUb, beta, pregLoop, (r * VL_B32));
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
            NormCommon::StoreRegForDtypeCallee(yOutUb + aStride * remainderA, yRemainder, pregLoop, (r * VL_B32));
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
        StoreAlign<M, StoreDist::DIST_PACK_B32>((meanOutAddr + i * VL_B16), output_mean, pregLoop);
        StoreAlign<M, StoreDist::DIST_PACK_B32>((rstdOutAddr + i * VL_B16), output_rstd, pregLoop);
    }
}

// ======================= layer_norm_v3_welford_multi_reduce.h =======================

#endif // LAYER_NORM_V3_VF_H
