/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l2_normalize_regbase_common.h
 * \brief L2Normalize arch35 (Ascend950 / regbase) common idioms.
 *
 * Shared constants + MicroAPI helpers for the four compute templates. Compute runs in fp32 (x cast to
 * fp32 on load, y cast back on store), matching the ascend910b reference (dynamic/l2_normalize.py,
 * which casts fp16 to fp32 before the square/sum/max/sqrt/div chain and casts the result back).
 *
 * The epsilon floor is applied to the SUM OF SQUARES and only then square-rooted:
 *   n = sqrt(max(sum(x^2), eps))
 * which is the ascend910b forward semantics. Do not copy the L2NormalizeGrad ordering
 * (max(sqrt(sum), eps)) here.
 */
#ifndef L2_NORMALIZE_REGBASE_COMMON_H
#define L2_NORMALIZE_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l2_normalize_tiling_data.h"

namespace L2Normalize {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

namespace L2NormalizeRegbase {
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
} // namespace L2NormalizeRegbase

constexpr uint32_t V_LENGTH = L2NormalizeRegbase::GetVRegSize() / sizeof(float); // fp32 lanes per VL (=64)
constexpr uint32_t FLOAT_NUM_BLOCK = 8;                                          // fp32 elements per 32B block
constexpr uint32_t HALF_NUM_BLOCK = 16;                                          // fp16 elements per 32B block
constexpr uint32_t FLOAT_NUM_2VL = 128; // 2 * V_LENGTH; ReduceSum AR row alignment
constexpr uint32_t DB_NUM = 2;
constexpr uint32_t DEPTH_TWO = 2;
// Full-row load is chosen when D (reduced-axis length) fits this many fp32 elements.
constexpr uint32_t UB_FACTOR_FULL_LOAD = 6144;
// Split-D processes the reduced axis in chunks of this many fp32 elements (2VL aligned).
constexpr uint32_t UB_FACTOR_SPLIT_D = static_cast<uint32_t>(L2N_SPLIT_D_CHUNK_ELEMENTS);
// Elementwise (empty axis) streams the flat element range in chunks of this many fp32 elements.
constexpr uint32_t UB_FACTOR_ELEMENTWISE = 8192;

// b16 (fp16) -> fp32 widening cast, zeroing masked-off lanes.
constexpr AscendC::MicroAPI::CastTrait castTraitB162B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

// fp32 -> b16 (fp16) narrowing cast, round-to-nearest, zeroing masked-off lanes.
constexpr AscendC::MicroAPI::CastTrait castTraitB322B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline T Min(T left, T right)
{
    return (left < right ? left : right);
}

// Balanced contiguous work partition. The first `remainder` cores receive one extra item.
__aicore__ inline void GetCoreRange(int64_t blockFactor, int64_t remainder, uint32_t coreIdx, int64_t& start,
                                    int64_t& count)
{
    const int64_t core = static_cast<int64_t>(coreIdx);
    count = blockFactor + (core < remainder ? 1 : 0);
    start = core * blockFactor + Min(core, remainder);
}

// Elements of T per 32B UB block (the row granularity DataCopyPad lays out).
template <typename T>
__aicore__ inline constexpr int64_t NumPerBlock()
{
    return IsSameType<T, float>::value ? static_cast<int64_t>(FLOAT_NUM_BLOCK) : static_cast<int64_t>(HALF_NUM_BLOCK);
}

// Load a VL of T from UB into a fp32 RegTensor, casting fp16 -> fp32 (fp32 passes through).
template <typename T>
__aicore__ inline void LoadAndCast(RegTensor<float>& dstReg, __ubuf__ T* srcAddr, MaskReg& maskReg, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dstReg, srcAddr + srcOffset);
    } else {
        RegTensor<T> dstRegB16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(dstRegB16, srcAddr + srcOffset);
        Cast<float, T, castTraitB162B32>(dstReg, dstRegB16, maskReg);
    }
}

// Store a fp32 y RegTensor to UB as T (fp32 passes through, fp16 casts + packs).
template <typename T>
__aicore__ inline void StoreOut(__ubuf__ T* dstAddr, uint32_t dstOffset, RegTensor<float>& yReg, MaskReg& maskReg)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dstAddr + dstOffset, yReg, maskReg);
    } else {
        RegTensor<T> yRegB16;
        Cast<T, float, castTraitB322B16>(yRegB16, yReg, maskReg);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(dstAddr + dstOffset, yRegB16, maskReg);
    }
}

// n = sqrt(max(sumSq, eps)) -- the ascend910b forward epsilon placement.
__aicore__ inline void SumSqToNorm(RegTensor<float>& nReg, RegTensor<float>& sumSqReg, float eps, MaskReg& maskReg)
{
    RegTensor<float> flooredReg;
    Maxs(flooredReg, sumSqReg, eps, maskReg);
    Sqrt(nReg, flooredReg, maskReg);
}

} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_COMMON_H
