/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file quant_max_v2_vf.h
 * \brief QuantMaxV2 named VF functions (__simd_vf__), launched via asc_vf_call.
 *
 * Bodies are the former __VEC_SCOPE__ blocks of the static/dynamic regbases.
 * VF functions take UB addresses and scalar arguments only; no scalar UB
 * access happens inside (the running group max is seeded with a BRC broadcast
 * load instead of a scalar GetValue).
 */

#ifndef QUANT_MAX_V2_VF_H
#define QUANT_MAX_V2_VF_H

#include "kernel_operator.h"
#include "../quant_max_v2_common.h"

namespace NsQuantMaxV2 {
using namespace AscendC;

// Bit mask clearing the bf16/fp16 sign bit: |x| compares equal as uint16.
constexpr uint16_t BF16_ABS_MASK = 0x7fff;

// Main quantize path shared by the static kernel and the dynamic second pass.
template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax, bool DualChain = false>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex,
                                              uint32_t vectorLength);

// Dynamic pass 1, BF16: bit-level |x| max of one tile into the 16-bit scratch.
__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vectorLengthB16);

// Dynamic pass 1, BF16: reduce the 16-bit tile scratch into one group max.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vectorLengthB16);

// Dynamic MergeScale, single group: max over the contiguous core-by-group buffer.
__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vectorLength);

// Dynamic MergeScale, numGroups >= 8: 4-way unrolled strided merge across cores.
__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vectorLength);

// Static/dynamic MergeAmax, numGroups >= 8: strided merge across cores.
__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vectorLength);

// amax output: FP32 -> T cast and pack.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vectorLength);

// Dynamic y_scale output: y_scale[g] = max(amax[g], 0) * invDstTypeMax.
// amax is a max of absolute values, so clamping at zero is the only special
// case; a multiply by the positive reciprocal keeps that exact.
// Template-mounted like the other VFs that take a float scalar argument.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vectorLength);

template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax, bool DualChain>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex,
                                              uint32_t vectorLength)
{
    uint16_t vfLoopNum = (dataCount + vectorLength - 1) / vectorLength;

    AscendC::Reg::RegTensor<T> vregX;
    AscendC::Reg::RegTensor<float> vregFloatAbsT;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    constexpr bool StaticBf16Bits = WriteY && ComputeMax && IsSameType<T, bfloat16_t>::value;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax1;
    AscendC::Reg::RegTensor<uint32_t> vregBitsAbs;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMask;
    AscendC::Reg::RegTensor<float> vregFloatX;
    AscendC::Reg::RegTensor<float> vregS;
    AscendC::Reg::RegTensor<float> vregFloatY;
    AscendC::Reg::RegTensor<U> vregY;

    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    uint32_t countOne = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(countOne);

    if constexpr (ComputeMax) {
        // Seed the running group max with a broadcast load of the previous
        // tile's stored value; vector loads are ordered after the prior VF's
        // stores, and no scalar UB access is allowed inside a VF function.
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32, maxAddr + groupIndex);
    }
    if constexpr (StaticBf16Bits) {
        // DIST_UNPACK_B16 leaves each BF16 value in the low half of a B32 lane.
        // The previous nonnegative maximum is exactly representable as BF16.
        AscendC::Reg::ShiftRights(vregBitsMax, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32, static_cast<int16_t>(16), maskAll);
        AscendC::Reg::Duplicate<uint32_t>(vregBitsMask, 0x7fff, maskAll);
    }
    if constexpr (WriteY) {
        AscendC::Reg::Duplicate<float>(vregS, scaleValue, mask);
    }

    uint32_t count = dataCount;
    if constexpr (ComputeMax && !WriteY && IsSameType<T, float>::value) {
        // N-3: fp32 pass1 abs-max — 4-way unrolled accumulator chains to break
        // the serial Max dependency, maskFull hoisted out of the loop (only
        // the tail needs a partial mask). Same pattern as Bf16TileMaxVf.
        uint32_t fullCount = vectorLength;
        AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
        const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
        uint32_t tailCount = dataCount % vectorLength;
        AscendC::Reg::RegTensor<float> vregAcc1;
        AscendC::Reg::RegTensor<float> vregAcc2;
        AscendC::Reg::RegTensor<float> vregAcc3;
        // Seed all four chains from the broadcast group max.
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc1, maxAddr + groupIndex);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc2, maxAddr + groupIndex);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc3, maxAddr + groupIndex);

        const uint16_t unroll4 = (fullLoops / 4) * 4;
        for (uint16_t block = 0; block < unroll4; block += 4) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + block * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 1) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc1, vregAcc1, vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 2) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 3) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc3, vregAcc3, vregFloatAbsT, maskFull);
        }
        // Remainder full blocks: single chain.
        for (uint16_t i = unroll4; i < fullLoops; ++i) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, maskFull);
        }
        // Tail block with exact mask.
        if (tailCount != 0) {
            mask = AscendC::Reg::UpdateMask<float>(tailCount);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + fullLoops * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, mask);
        }
        // Merge the four chains and fall through to the common Reduce+Store.
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc1,
                                                                       maskAll);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregAcc3, maskAll);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc2,
                                                                       maskAll);
    } else {
        // S4-1: maskFull hoisted out of the loop — the per-iteration
        // UpdateMask(count) is loop-invariant for every full block (count >=
        // vectorLength there), only the tail block needs an exact mask. This
        // loop is the per-tile body of the static single pass and the dynamic
        // pass2 for every dtype.
        const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
        uint32_t tailCount = dataCount % vectorLength;
        uint32_t fullCount = vectorLength;
        AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
        uint16_t firstSingleLoop = 0;
        if constexpr (WriteY && ComputeMax) {
            // Static quantization: two independent source/compute chains let
            // loads and arithmetic overlap while each max chain advances on
            // every other vector. Preserve the original cast traits and stores.
            AscendC::Reg::RegTensor<T> vregX1;
            AscendC::Reg::RegTensor<float> vregFloatX1;
            AscendC::Reg::RegTensor<float> vregFloatAbs1;
            AscendC::Reg::RegTensor<float> vregTileMaxFp32_1;
            AscendC::Reg::RegTensor<float> vregFloatY1;
            AscendC::Reg::RegTensor<U> vregY1;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32_1,
                                                                                 maxAddr + groupIndex);
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::ShiftRights(vregBitsMax1, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32_1, static_cast<int16_t>(16),
                                          maskAll);
            }
            const uint16_t pairedLoops = (fullLoops / 2) * 2;
            for (uint16_t i = 0; i < pairedLoops; i += 2) {
                if constexpr (IsSameType<T, float>::value) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                      xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX1,
                                                                                      xAddr + (i + 1) * vectorLength);
                } else if constexpr (IsSameType<T, half>::value) {
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                           xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX1, xAddr + (i + 1) * vectorLength);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX1, vregX1, maskFull);
                } else {
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX, xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX1, xAddr + (i + 1) * vectorLength);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX1, vregX1, maskFull);
                }
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, maskFull);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                      vregBitsAbs, maskFull);
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX1, vregBitsMask, maskFull);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax1, vregBitsMax1,
                                                                                      vregBitsAbs, maskFull);
                } else {
                    AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                    AscendC::Reg::Abs<float>(vregFloatAbs1, vregFloatX1, maskFull);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                   vregFloatAbsT, maskFull);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32_1, vregTileMaxFp32_1,
                                                                                   vregFloatAbs1, maskFull);
                }
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                AscendC::Reg::Mul(vregFloatY1, vregFloatX1, vregS, maskFull);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY1, vregFloatY1, maskFull);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY1, vregFloatY1, maskFull);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY1, vregFloatY1, maskFull);
                }
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                            maskFull);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + (i + 1) * vectorLength, vregY1,
                                                                            maskFull);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                  vregBitsMax1, maskAll);
            } else {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregTileMaxFp32_1, maskAll);
            }
            firstSingleLoop = pairedLoops;
        } else if constexpr (WriteY && !ComputeMax && DualChain && IsSameType<T, bfloat16_t>::value) {
            // B2 P1-A: dual-chain software pipelining for the dynamic pass2
            // (compile-time DualChain: separate instantiation keeps the
            // single-chain variant free of the paired-loop registers).
            // quantize loop, bf16 only. Same shape as the static paired ring
            // minus the max chains: two independent load->cast->mul->cast->
            // store chains let the loads of vector i+1 overlap the arithmetic
            // of vector i. fp16 stays single-chain (Route A: vec is the U
            // numerator — pairing lowers U 2-4pt); fp32 stays single-chain
            // (Route B: vec is off the critical chain, no wall to cut).
            AscendC::Reg::RegTensor<bfloat16_t> vregX1;
            AscendC::Reg::RegTensor<float> vregFloatX1;
            AscendC::Reg::RegTensor<float> vregFloatY1;
            AscendC::Reg::RegTensor<U> vregY1;
            const uint16_t pairedLoops = (fullLoops / 2) * 2;
            for (uint16_t i = 0; i < pairedLoops; i += 2) {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xAddr + i * vectorLength);
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX1, xAddr + (i + 1) * vectorLength);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, maskFull);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX1, vregX1, maskFull);
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                AscendC::Reg::Mul(vregFloatY1, vregFloatX1, vregS, maskFull);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY1, vregFloatY1, maskFull);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY1, vregFloatY1, maskFull);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY1, vregFloatY1, maskFull);
                }
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                            maskFull);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + (i + 1) * vectorLength,
                                                                            vregY1, maskFull);
            }
            firstSingleLoop = pairedLoops;
        }
        // Static: at most one full vector remains. Dynamic: unchanged loop.
        for (uint16_t i = firstSingleLoop; i < fullLoops; ++i) {
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vectorLength);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xAddr + i * vectorLength);
                AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, maskFull);
            } else {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                             xAddr + i * vectorLength);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, maskFull);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, maskFull);
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax, vregBitsAbs,
                                                                                  maskFull);
            } else if constexpr (ComputeMax) {
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, maskFull);
            }
            if constexpr (WriteY) {
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                }
            }
        }
        if (tailCount != 0) {
            mask = AscendC::Reg::UpdateMask<float>(tailCount);
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + fullLoops * vectorLength);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xAddr + fullLoops * vectorLength);
                AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(vregFloatX,
                                                                                                          vregX, mask);
            } else {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xAddr + fullLoops * vectorLength);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, mask);
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax, vregBitsAbs,
                                                                                  mask);
            } else if constexpr (ComputeMax) {
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, mask);
            }
            if constexpr (WriteY) {
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                }
            }
        }
    } // else (non-N3 path)

    if constexpr (StaticBf16Bits) {
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregBitsMax, vregBitsMax, maskAll);
        AscendC::Reg::ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32, vregBitsMax, static_cast<int16_t>(16), maskAll);
    }
    if constexpr (ComputeMax) {
        if constexpr (!StaticBf16Bits) {
            AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, maskAll);
        }
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxAddr + groupIndex, vregTileMaxFp32,
                                                                                maskOne);
    }
}

__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vectorLengthB16)
{
    const uint16_t loopNum = (dataCount + vectorLengthB16 - 1) / vectorLengthB16;

    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregAbs;
    AscendC::Reg::RegTensor<uint16_t> vregAbsMask;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax0;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax1;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax2;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax3;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t fullCount = vectorLengthB16;
    AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<uint16_t>(fullCount);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<uint16_t>(one);

    AscendC::Reg::Duplicate<uint16_t>(vregAbsMask, BF16_ABS_MASK, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax0, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax1, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax2, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax3, 0, maskAll);
    uint16_t fullLoopNum = ((dataCount / vectorLengthB16) / 4) * 4;
    for (uint16_t block = 0; block < fullLoopNum; block += 4) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + block * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 1) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 2) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 3) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                          maskFull);
    }
    uint16_t tailStart = fullLoopNum;
    for (uint16_t i = tailStart; i < loopNum; ++i) {
        // At most three complete vectors plus one partial vector remain.
        // Keep the exact mask on the partial vector so stale UB padding
        // cannot contribute to the maximum.
        uint32_t remaining = static_cast<uint32_t>(dataCount - i * vectorLengthB16);
        mask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + i * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, mask);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs, mask);
    }

    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax1,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregTileMax3,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax2,
                                                                      maskAll);
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax0, vregTileMax0, maskAll);
    AscendC::Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(tileMaxAddr + tileMaxCount, vregTileMax0,
                                                                               maskOne);
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vectorLengthB16)
{
    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax;
    AscendC::Reg::RegTensor<bfloat16_t> vregTileMaxBf16;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg tileMask = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    const uint16_t loopNum = static_cast<uint16_t>((count + vectorLengthB16 - 1) / vectorLengthB16);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax, 0, maskAll);
    for (uint16_t i = 0; i < loopNum; ++i) {
        uint32_t remaining = count - i * vectorLengthB16;
        tileMask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             tileMaxAddr + i * vectorLengthB16);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax, vregTileMax, vregInput,
                                                                          tileMask);
    }
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax, vregTileMax, maskAll);
    vregTileMaxBf16 = (AscendC::Reg::RegTensor<bfloat16_t>&)vregTileMax;
    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
        vregTileMaxFp32, vregTileMaxBf16, maskOne);
    AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(groupMaxAddr, vregTileMaxFp32, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregMax, 0.0f, maskAll);
    uint16_t loops = (count + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart, groupMaxAddr + i * vectorLength);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregMax, vregMax, vregPart, mask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregMax, vregMax, maskAll);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mergedAddr, vregMax, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregMax1;
    AscendC::Reg::RegTensor<float> vregMax2;
    AscendC::Reg::RegTensor<float> vregMax3;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax1, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax2, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax3, 0.0f, mask);
        uint16_t fullCoreNum = (actualCoreNum / 4) * 4;
        for (uint16_t core = 0; core < fullCoreNum; core += 4) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 1) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 2) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 3) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart, mask);
        }
        for (uint16_t core = fullCoreNum; core < actualCoreNum; ++core) {
            // No runtime branch inside a VF body (KERNEL-13): the remainder is
            // at most 3 cores, accumulated into one chain; Max is associative.
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
        }
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax1, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregMax3, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax2, mask);
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vectorLength, vregMax, mask);
    }
}

__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        for (uint16_t core = 0; core < actualCoreNum; ++core) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
        }
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vectorLength, vregMax, mask);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregFloat;
    AscendC::Reg::RegTensor<T> vregOut;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskU8 = AscendC::Reg::CreateMask<uint8_t>();
    uint32_t count = numGroups;
    uint16_t vfLoopNum = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < vfLoopNum; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloat, mergedAddr + i * vectorLength);
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            AscendC::Reg::Cast<T, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_X_DETYPE>(
                vregOut, vregFloat, maskU8);
            AscendC::Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(amaxAddr + i * vectorLength, vregOut, mask);
        } else {
            AscendC::Reg::StoreAlign<T>(amaxAddr + i * vectorLength, vregFloat, mask);
        }
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregAmax;
    AscendC::Reg::RegTensor<float> vregScale;
    AscendC::Reg::RegTensor<float> vregZero;
    AscendC::Reg::RegTensor<float> vregInv;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregZero, 0.0f, maskAll);
    AscendC::Reg::Duplicate<float>(vregInv, invDstTypeMax, maskAll);
    const uint16_t loops = static_cast<uint16_t>((numGroups + vectorLength - 1) / vectorLength);
    for (uint16_t i = 0; i < loops; ++i) {
        // Per-iteration remaining keeps the tail mask exact (the constant-
        // count variant would full-mask the last block and read past the
        // groupStride-padded buffer).
        uint32_t remaining = numGroups - i * vectorLength;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregAmax, amaxAddr + i * vectorLength);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregAmax, vregAmax, vregZero, mask);
        AscendC::Reg::Mul(vregScale, vregAmax, vregInv, mask);
        AscendC::Reg::StoreAlign<float>(yScaleAddr + i * vectorLength, vregScale, mask);
    }
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_VF_H
