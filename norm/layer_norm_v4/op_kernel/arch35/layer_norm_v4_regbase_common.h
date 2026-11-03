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
 * \file layer_norm_v4_regbase_common.h
 * \brief
 */

#ifndef LAYER_NORM_V4_REGBASE_COMMON_H
#define LAYER_NORM_V4_REGBASE_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace LayerNormV4 {
using namespace AscendC;
using AscendC::Reg::StoreAlign;

constexpr static int64_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t FLOAT_BYTES = 4;
constexpr static int64_t MAX_STRIDE = 65535;
constexpr static int64_t DOUBLE_BUFFER = 2;
constexpr static int64_t LOOP_HIGH_SHIFT = 21;
constexpr static int64_t LOOP_STRIDE_HIGH_SHIFT = 40;
constexpr static uint32_t NUM_TWO = 2;
constexpr static float POS_INF = 3.40282366920938E+38;
constexpr static float zero = 0.0f;
constexpr static uint32_t VL_B32 = GetVecLen() / sizeof(float);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// __simd_vf__ bodies of this directory's kernels.
// Internal section file: included here (after the shared constants above are defined)
// so every layer_norm_v4 kernel that includes this file compiles them.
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

// ======================= layer_norm_v4_regbase_common.h =======================

// VF body of CastBatchMeanRstdToDtype.
template <typename M>
__simd_vf__ inline void LayerNormV4CastBatchMeanRstdToDtypeVF(__ubuf__ float* batchMeanInAddr,
                                                              __ubuf__ float* batchRstdInAddr,
                                                              __ubuf__ M* batchMeanOutAddr,
                                                              __ubuf__ M* batchRstdOutAddr, uint64_t currentANum)
{
    constexpr uint32_t vlF32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t vlMean = AscendC::VECTOR_REG_WIDTH / sizeof(M);
    uint32_t castCount = static_cast<uint32_t>(currentANum);
    uint16_t castLoops = static_cast<uint32_t>((castCount + vlF32 - 1) / vlF32);
    AscendC::Reg::RegTensor<float> input_mean;
    AscendC::Reg::RegTensor<float> input_rstd;
    AscendC::Reg::RegTensor<M> output_mean;
    AscendC::Reg::RegTensor<M> output_rstd;
    AscendC::Reg::MaskReg pregLoop;
    for (uint16_t i = 0; i < castLoops; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(castCount);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(input_mean, batchMeanInAddr + vlF32 * i);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(input_rstd, batchRstdInAddr + vlF32 * i);
        Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
        Cast<M, float, castTraitB322B16>(output_rstd, input_rstd, pregLoop);
        StoreAlign<M, AscendC::Reg::StoreDist::DIST_PACK_B32>(batchMeanOutAddr + static_cast<uint32_t>(i * vlMean),
                                                              output_mean, pregLoop);
        StoreAlign<M, AscendC::Reg::StoreDist::DIST_PACK_B32>(batchRstdOutAddr + static_cast<uint32_t>(i * vlMean),
                                                              output_rstd, pregLoop);
    }
}

// ======================= layer_norm_v4_welford.h =======================

// VF body of LayerNormV4RegbaseWelford::WelfordInitialize (vlB32 is the wrapper-computed
// LayerNormV4Regbase::GetVRegSize() / sizeof(float), following the "GetVRegSize is
// evaluated in the wrapper" rule).
__simd_vf__ inline void LayerNormV4WelfordInitializeVF(__ubuf__ float* meamPtr, __ubuf__ float* variancePtr,
                                                       uint32_t count, uint16_t loopTimes, uint32_t vlB32)
{
    AscendC::Reg::RegTensor<float> xReg;
    AscendC::Reg::MaskReg pMask;
    Duplicate(xReg, 0.0f);
    for (uint16_t i = 0; i < loopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        StoreAlign((__ubuf__ float*)meamPtr + static_cast<uint32_t>(i * vlB32), xReg, pMask);
        StoreAlign((__ubuf__ float*)variancePtr + static_cast<uint32_t>(i * vlB32), xReg, pMask);
    }
}

// ======================= layer_norm_v4_two_pass_perf.h =======================

// VF body of LayerNormV4RegbaseTwoPassPerf::CalculateMeanVarRLessThanVL.
template <typename T>
__simd_vf__ inline void LayerNormV4CalculateMeanVarRLessThanVLVF(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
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

// VF body of LayerNormV4RegbaseTwoPassPerf::CalculateMeanVarRLessThanTwoVL.
template <typename T>
__simd_vf__ inline void LayerNormV4CalculateMeanVarRLessThanTwoVLVF(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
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

// VF body of LayerNormV4RegbaseTwoPassPerf::CalculateMeanVarRCommon. Mean pass writes tmpUb/meanInUb, var pass reads
// meanInUb; the two passes are two braced sections of one VF body so their data dependency stays inside a single
// sub-task.
template <typename T, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void LayerNormV4CalculateMeanVarRCommonVF(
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
            for (uint16_t a = 0; a < currentANum; a++) {
                uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
                MaskReg pregLast = UpdateMask<float>(lastTailNum);
                RegTensor<float> shlReg;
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

// VF body of LayerNormV4RegbaseTwoPassPerf::CalculateNormalizeVF.
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV4CalculateNormalizeVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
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
template <typename M>
__aicore__ inline void CastBatchMeanRstdToDtype(__ubuf__ float* batchMeanInAddr, __ubuf__ float* batchRstdInAddr,
                                                __ubuf__ M* batchMeanOutAddr, __ubuf__ M* batchRstdOutAddr,
                                                uint64_t currentANum)
{
    asc_vf_call<LayerNormV4CastBatchMeanRstdToDtypeVF<M>>(batchMeanInAddr, batchRstdInAddr, batchMeanOutAddr,
                                                          batchRstdOutAddr, currentANum);
}

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_REGBASE_COMMON_H
