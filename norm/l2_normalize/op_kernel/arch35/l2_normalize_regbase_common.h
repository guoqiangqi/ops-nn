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
 * \brief L2Normalize arch35 (Ascend950 / regbase) common components.
 *
 * Shared constants + Reg helpers for the compute templates.
 * FP16 inputs are upcast to FP32 inside the VF registers (spec
 * numerical_stability.fp16_upcast_to_fp32): the square / sum / max / sqrt / div
 * chain runs entirely in FP32 and is narrowed back to FP16 on store, so no FP32
 * intermediate UB buffer is ever materialized.
 */

#ifndef L2_NORMALIZE_REGBASE_COMMON_H
#define L2_NORMALIZE_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l2_normalize_tiling_data.h"

namespace L2Normalize {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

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
constexpr uint32_t DB_NUM = 2;          // double buffer
constexpr uint32_t DEPTH_TWO = 2;
// AR_SPLIT_D scalar-result slots: 1 fp32 each, allocated at the 32B TBuf granularity.
constexpr uint32_t CHUNK_RESULT_BYTES = 32; // Level 2 ReduceSum result slot
constexpr uint32_t TMP_SUM_BYTES = 32;      // row denominator slot (rowAcc / tmpSumBuf)
// One full vector register (256B): slack added to each queue instance so that the
// unmasked full-register vlds loads of the last (partial) repeat of the last row
// never read past the buffer end. Covered by the host UB_RESERVED margin.
constexpr uint32_t VREG_SLACK_BYTES = 256;

// b16 (fp16) -> fp32 widening cast, zeroing masked-off lanes (grad regbase_common.h trait).
constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

// fp32 -> b16 (fp16) narrowing cast, round-to-nearest, zeroing masked-off lanes.
constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline T Min(T left, T right)
{
    return (left < right ? left : right);
}

// Load a VL of T from UB into a fp32 RegTensor, casting fp16 -> fp32 (fp32 passes through).
template <typename T>
__aicore__ inline void LoadAndCast(RegTensor<float>& dstReg, __local_mem__ T* srcAddr, MaskReg& maskReg,
                                   uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstReg, srcAddr + srcOffset);
    } else {
        RegTensor<T> dstRegB16;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(dstRegB16, srcAddr + srcOffset);
        Cast<float, T, castTraitB162B32>(dstReg, dstRegB16, maskReg);
    }
}

// Store a fp32 y RegTensor to UB as T (fp32 passes through, fp16 casts + packs).
template <typename T>
__aicore__ inline void StoreY(__local_mem__ T* dstAddr, uint32_t dstOffset, RegTensor<float>& yReg, MaskReg& maskReg)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstAddr + dstOffset, yReg, maskReg);
    } else {
        RegTensor<T> yRegB16;
        Cast<T, float, castTraitB322B16>(yRegB16, yReg, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr + dstOffset, yRegB16, maskReg);
    }
}

// ReduceSum sharedTmpBuffer size (DESIGN.md §3.9, ar-fullload.md §2.2):
// repeats = ceil(rLengthAlign / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096.
__aicore__ inline uint64_t ComputeReduceBufSize(uint64_t rLengthAlign)
{
    constexpr uint64_t
        REDUCE_TMPBUF_MIN = 4096UL; // ReduceSum sharedTmpBuffer lower bound (mirror of host REDUCE_TMPBUF_MIN)
    constexpr uint64_t REDUCE_REPEAT_ALIGN = 8UL; // repeat alignment granularity of the reduce tmpBuf formula
    uint64_t repeats = (rLengthAlign + V_LENGTH - 1) / V_LENGTH;
    uint64_t tmpBufSize = ((repeats + REDUCE_REPEAT_ALIGN - 1) / REDUCE_REPEAT_ALIGN) * REDUCE_REPEAT_ALIGN *
                          sizeof(float);
    return (tmpBufSize < REDUCE_TMPBUF_MIN) ? REDUCE_TMPBUF_MIN : tmpBufSize;
}

} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_COMMON_H
