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

/*!
 * \file layer_norm_v3_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for the kernels of
 *        layer_norm_v3_common.h / _two_pass.h / _no_reduce.h /
 * _norm_not_equal_params.h / _two_pass_perf.h / _welford_multi_reduce.h.
 *
 * Internal implementation section of layer_norm_v3_common.h: include only from
 * layer_norm_v3_common.h (inside namespace LayerNormV3, after the shared
 * constants VL_B32 / VL_B16 / NUM_TWO / castTraitB162B32 / castTraitB322B16 are
 * defined), so the VF bodies below can reference them directly.
 *
 * Naming: "LayerNormV3<Entry>VF" is the VF body launched by the __aicore__
 * wrapper
 * "<Entry>" in the host files; "__simd_callee__" free functions are the
 * VF-callable variants of the __aicore__ helpers / class members, called only
 * from VF bodies.
 */

#ifndef LAYER_NORM_V3_VF_H
#define LAYER_NORM_V3_VF_H

#include "../../../norm_common/reduce_common_regbase.h"
#include "kernel_operator.h"

using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::Cast;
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

// __simd_callee__ variant of the layer_norm_v3_common.h free template; only
// called from VF bodies.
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

// __simd_callee__ variant of the layer_norm_v3_common.h free template; only
// called from VF bodies.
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

// __simd_callee__ variant of the LayerNormV3RegbaseNoReduce member template;
// only called from VF bodies.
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

// __simd_callee__ variant of the LayerNormV3WelfordMultiReduce member template;
// only called from VF bodies.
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

// __simd_callee__ variant of the LayerNormV3WelfordMultiReduce member template;
// only called from VF bodies.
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
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<M>(i, vlMean);
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>(batchMeanOutAddr, output_mean, arOff0, pregLoop);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<M>(i, vlMean);
        Reg::StoreAlign<M, Reg::StoreDist::DIST_PACK_B32>(batchLastoutOutAddr, output_lastout, arOff1, pregLoop);
    }
}

// ======================= layer_norm_v3_no_reduce.h =======================

// ======================= layer_norm_v3_norm_not_equal_params.h /
// layer_norm_v3_two_pass_perf.h (identical shared bodies)
// =======================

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
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
            xInUb, x, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, aStride)) Muls(meanSum, x, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregLoop);
        Muls(mean, mean, nCorrectionFactor, pregOne);
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(a, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb, mean, arOff2, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub, x, meanDup, pregLoop);
        NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(xSubMeanUb, xMeanSub, pregLoop,
                                                            AscendC::Reg::CreateAddrReg<T>(a, aStride))
            Mul(square, xMeanSub, xMeanSub, pregLoop);
        Muls(varSum, square, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregLoop);
        Muls(var, var, nCorrectionFactor, pregOne);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(a, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb, var, arOff3, pregOne);
    }
}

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
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(xInUb, x1, pregFull,
                                                           AscendC::Reg::CreateAddrReg<T>(a, aStride))
            NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(xInUb + VL_B32, x2, pregTail,
                                                               AscendC::Reg::CreateAddrReg<T>(a, aStride))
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
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(a, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb, mean, arOff4, pregOne);

        Duplicate(meanDup, mean, pregFull);
        Sub(xMeanSub1, x1, meanDup, pregFull);
        Sub(xMeanSub2, x2, meanDup, pregTail);
        NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(xSubMeanUb, xMeanSub1, pregFull,
                                                            AscendC::Reg::CreateAddrReg<T>(a, aStride))
            NormCommonRegbase::StoreRegForDtypeCallee<T>(xSubMeanUb + VL_B32, xMeanSub2, pregTail,
                                                         AscendC::Reg::CreateAddrReg<T>(a, aStride))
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
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(a, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb, var, arOff5, pregOne);
    }
}

// ======================= layer_norm_v3_norm_not_equal_params.h
// =======================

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
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(a, NUM_TWO);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb, arOff6);
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(a, NUM_TWO);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair, arOff7);
        uint32_t sreg0 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg0);
            NormCommonRegbase::LoadRegForDtypeCallee<T>(
                xSubMeanUb, x1, pregLoop,
                AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, static_cast<uint32_t>(NUM_TWO) * aStride))
                NormCommonRegbase::LoadRegForDtypeCallee<T>(
                    xSubMeanUb + aStride, x2, pregLoop,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, static_cast<uint32_t>(NUM_TWO) * aStride))
                    Mul(y1, x1, rsqrt1, pregLoop);
            Mul(y2, x2, rsqrt2, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(gammaInUb, gamma, pregLoop,
                                                                   AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(betaInUb, beta, pregLoop,
                                                                   AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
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
            NormCommonRegbase::StoreRegForDtypeCallee<T>(
                yOutUb, y1, pregLoop,
                AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, static_cast<uint32_t>(NUM_TWO) * aStride))
                NormCommonRegbase::StoreRegForDtypeCallee<T>(
                    yOutUb + aStride, y2, pregLoop,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, static_cast<uint32_t>(NUM_TWO) * aStride))
        }
    }
    for (uint16_t a = 0; a < remainderLoop; a++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
        uint32_t sreg1 = reduceNum;
        for (uint16_t r = 0; r < loopCount; r++) {
            pregLoop = UpdateMask<float>(sreg1);
            NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop,
                                                               AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
                Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
            if constexpr (HAS_GAMMA_FLAG) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(gammaInUb, gamma, pregLoop,
                                                                   AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
            }
            if constexpr (HAS_BETA_FLAG) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(betaInUb, beta, pregLoop,
                                                                   AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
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
            NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(yOutUb + aStride * remainderA, yRemainder, pregLoop,
                                                                AscendC::Reg::CreateAddrReg<T>(r, VL_B32))
        }
    }
}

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
        AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<M>(i, VL_B16);
        StoreAlign<M, StoreDist::DIST_PACK_B32>(meanOutAddr, output_mean, arOff8, pregLoop);
        AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<M>(i, VL_B16);
        StoreAlign<M, StoreDist::DIST_PACK_B32>(rstdOutAddr, output_rstd, arOff9, pregLoop);
    }
}

// ======================= layer_norm_v3_welford_multi_reduce.h
// =======================

#endif // LAYER_NORM_V3_VF_H
