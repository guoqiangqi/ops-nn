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
 * \file grouped_quant_max_v2_vf.h
 * \brief GroupedQuantMaxV2 named VF functions (__simd_vf__), launched via asc_vf_call.
 *
 * Bodies are the former __VEC_SCOPE__ blocks of the static/dynamic regbases.
 * VF functions take UB addresses and scalar arguments only; no scalar UB
 * access happens inside (the running group max is seeded with a BRC broadcast
 * load instead of a scalar GetValue).
 */

#ifndef GROUPED_QUANT_MAX_V2_VF_H
#define GROUPED_QUANT_MAX_V2_VF_H

#include "kernel_operator.h"
#include "../grouped_quant_max_v2_common.h"

namespace GroupedQuantMaxV2 {
using namespace AscendC;

// Main quantize path shared by the static kernel and the dynamic second pass.
template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex, uint32_t vl);

// Dynamic pass 1, BF16: bit-level |x| max of one tile into the 16-bit scratch.
__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vlB16);

// Dynamic pass 1, BF16: reduce the 16-bit tile scratch into one group max.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vlB16);

// Dynamic MergeScale, single group: max over the contiguous core-by-group buffer.
__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vl);

// Dynamic MergeScale, numGroups >= 8: 4-way unrolled strided merge across cores.
__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vl);

// Static/dynamic MergeAmax, numGroups >= 8: strided merge across cores.
__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vl);

// amax output: FP32 -> T cast and pack.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vl);

// Dynamic y_scale output: y_scale[g] = max(amax[g], 0) * invDstTypeMax.
// amax is a max of absolute values, so clamping at zero is the only special
// case; a multiply by the positive reciprocal keeps that exact.
// Template-mounted like the other VFs that take a float scalar argument.
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vl);

template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex, uint32_t vl)
{
    uint16_t vfLoopNum = (dataCount + vl - 1) / vl;

    AscendC::Reg::RegTensor<T> vregX;
    AscendC::Reg::RegTensor<float> vregFloatAbsT;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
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
    if constexpr (WriteY) {
        AscendC::Reg::Duplicate<float>(vregS, scaleValue, mask);
    }

    uint32_t count = dataCount;
    for (uint16_t i = 0; i < vfLoopNum; i++) {
        mask = AscendC::Reg::UpdateMask<float>(count);

        if constexpr (IsSameType<T, float>::value) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vl);
        } else if constexpr (IsSameType<T, half>::value) {
            AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xAddr + i * vl);
            AscendC::Reg::Cast<float, half, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                vregFloatX, vregX, mask);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xAddr + i * vl);
            AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                vregFloatX, vregX, mask);
        }

        if constexpr (ComputeMax) {
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, mask);
        }
        if constexpr (WriteY) {
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vl, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vl, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vl, vregY, mask);
            }
        }
    }

    if constexpr (ComputeMax) {
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, maskAll);
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxAddr + groupIndex, vregTileMaxFp32,
                                                                                maskOne);
    }
}

__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vlB16)
{
    const uint16_t loopNum = (dataCount + vlB16 - 1) / vlB16;

    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregAbs;
    AscendC::Reg::RegTensor<uint16_t> vregAbsMask;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax0;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax1;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax2;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax3;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t fullCount = vlB16;
    AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<uint16_t>(fullCount);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<uint16_t>(one);

    AscendC::Reg::Duplicate<uint16_t>(vregAbsMask, 0x7fff, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax0, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax1, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax2, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax3, 0, maskAll);
    uint16_t fullLoopNum = (loopNum / 4) * 4;
    for (uint16_t block = 0; block < fullLoopNum; block += 4) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + block * vlB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + (block + 1) * vlB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + (block + 2) * vlB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + (block + 3) * vlB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                          maskFull);
    }
    uint16_t tailStart = fullLoopNum;
    for (uint16_t i = tailStart; i < loopNum; ++i) {
        uint32_t remaining = static_cast<uint32_t>(dataCount - i * vlB16);
        mask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + i * vlB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, mask);
        if ((i & 3) == 0) {
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                              mask);
        } else if ((i & 3) == 1) {
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                              mask);
        } else if ((i & 3) == 2) {
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                              mask);
        } else {
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                              mask);
        }
    }

    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax1,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregTileMax3,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax2,
                                                                      maskAll);
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax0, vregTileMax0, maskAll);
    AscendC::Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(tileMaxAddr + tileMaxCount,
                                                                               vregTileMax0, maskOne);
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vlB16)
{
    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax;
    AscendC::Reg::RegTensor<bfloat16_t> vregTileMaxBf16;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg tileMask = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    const uint16_t loopNum = static_cast<uint16_t>((count + vlB16 - 1) / vlB16);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax, 0, maskAll);
    for (uint16_t i = 0; i < loopNum; ++i) {
        uint32_t remaining = count - i * vlB16;
        tileMask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, tileMaxAddr + i * vlB16);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax, vregTileMax, vregInput,
                                                                          tileMask);
    }
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax, vregTileMax, maskAll);
    vregTileMaxBf16 = (AscendC::Reg::RegTensor<bfloat16_t>&)vregTileMax;
    AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
        vregTileMaxFp32, vregTileMaxBf16, maskOne);
    AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(groupMaxAddr, vregTileMaxFp32, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vl)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregMax, 0.0f, maskAll);
    uint16_t loops = (count + vl - 1) / vl;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart, groupMaxAddr + i * vl);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregMax, vregMax, vregPart, mask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregMax, vregMax, maskAll);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mergedAddr, vregMax, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vl)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregMax1;
    AscendC::Reg::RegTensor<float> vregMax2;
    AscendC::Reg::RegTensor<float> vregMax3;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vl - 1) / vl;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax1, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax2, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax3, 0.0f, mask);
        uint16_t fullCoreNum = (actualCoreNum / 4) * 4;
        for (uint16_t core = 0; core < fullCoreNum; core += 4) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart,
                                                                              groupMaxAddr + core * groupStride +
                                                                                  i * vl);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 1) * groupStride + i * vl);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 2) * groupStride + i * vl);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 3) * groupStride + i * vl);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart, mask);
        }
        for (uint16_t core = fullCoreNum; core < actualCoreNum; ++core) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart,
                                                                              groupMaxAddr + core * groupStride +
                                                                                  i * vl);
            if ((core & 3) == 0) {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
            } else if ((core & 3) == 1) {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart, mask);
            } else if ((core & 3) == 2) {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart, mask);
            } else {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart, mask);
            }
        }
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax1, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregMax3, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax2, mask);
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vl, vregMax, mask);
    }
}

__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vl)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vl - 1) / vl;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        for (uint16_t core = 0; core < actualCoreNum; ++core) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart,
                                                                              groupMaxAddr + core * groupStride +
                                                                                  i * vl);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
        }
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vl, vregMax, mask);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vl)
{
    AscendC::Reg::RegTensor<float> vregFloat;
    AscendC::Reg::RegTensor<T> vregOut;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskU8 = AscendC::Reg::CreateMask<uint8_t>();
    uint32_t count = numGroups;
    uint16_t vfLoopNum = (numGroups + vl - 1) / vl;
    for (uint16_t i = 0; i < vfLoopNum; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloat, mergedAddr + i * vl);
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            AscendC::Reg::Cast<T, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_X_DETYPE>(
                vregOut, vregFloat, maskU8);
            AscendC::Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(amaxAddr + i * vl, vregOut, mask);
        } else {
            AscendC::Reg::StoreAlign<T>(amaxAddr + i * vl, vregFloat, mask);
        }
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vl)
{
    AscendC::Reg::RegTensor<float> vregAmax;
    AscendC::Reg::RegTensor<float> vregScale;
    AscendC::Reg::RegTensor<float> vregZero;
    AscendC::Reg::RegTensor<float> vregInv;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregZero, 0.0f, maskAll);
    AscendC::Reg::Duplicate<float>(vregInv, invDstTypeMax, maskAll);
    const uint16_t loops = static_cast<uint16_t>((numGroups + vl - 1) / vl);
    for (uint16_t i = 0; i < loops; ++i) {
        // Per-iteration remaining keeps the tail mask exact (the constant-
        // count variant would full-mask the last block and read past the
        // groupStride-padded buffer).
        uint32_t remaining = numGroups - i * vl;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregAmax, amaxAddr + i * vl);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregAmax, vregAmax, vregZero, mask);
        AscendC::Reg::Mul(vregScale, vregAmax, vregInv, mask);
        AscendC::Reg::StoreAlign<float>(yScaleAddr + i * vl, vregScale, mask);
    }
}

} // namespace GroupedQuantMaxV2
#endif // GROUPED_QUANT_MAX_V2_VF_H
