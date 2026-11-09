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
 * \file quant_max_v2_common.h
 * \brief QuantMaxV2 kernel base
 */

#ifndef QUANT_MAX_V2_COMMON_H
#define QUANT_MAX_V2_COMMON_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "op_kernel/platform_util.h"
#include "quant_max_v2_struct.h"

namespace NsQuantMaxV2 {
using namespace AscendC;
using namespace Ops::Base;

// Keep the verified reciprocal experiment available to both schedules.
// Adjacent package measurements did not show a consistent overall gain.
constexpr bool QUANT_MAX_V2_USE_RECIPROCAL_DIVISION = false;

// Host computes floor(2^32 / divisor). For a 32-bit nonnegative numerator,
// multiply-high underestimates floor(n / divisor) by at most one. Correcting
// the remainder therefore preserves exact offsets, including tile boundaries.
__aicore__ inline int64_t QuantMaxExactDivide(int64_t numerator, int64_t divisor, uint32_t reciprocal)
{
    if constexpr (!QUANT_MAX_V2_USE_RECIPROCAL_DIVISION) {
        return numerator / divisor;
    }
    if (divisor == 1) {
        return numerator;
    }
    if (static_cast<uint64_t>(numerator) > 0xffffffffULL || reciprocal == 0) {
        return numerator / divisor;
    }
    const uint64_t quotient = (static_cast<uint64_t>(numerator) * reciprocal) >> 32;
    const uint64_t remainder = static_cast<uint64_t>(numerator) - quotient * divisor;
    return static_cast<int64_t>(quotient + (remainder >= static_cast<uint64_t>(divisor)));
}

template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2Base {
public:
    __aicore__ inline QuantMaxV2Base(){};

protected:
    // Cast traits are consumed by the free __simd_vf__ functions, which cannot
    // reach protected members, so they must stay public.
public:
    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_HALF_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_BF16_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        RoundMode::UNKNOWN};

    static constexpr AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_HIFP8 = []() {
        if constexpr (RoundMode == TPL_ROUND_MODE_HYBRID) {
            return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                           AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_HYBRID};
        } else {
            return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                           AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
        }
    }();

    static constexpr AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_X_DETYPE = []() {
        return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                       AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    }();

    static constexpr AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_FP8E5M2 = []() {
        return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                       AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    }();

    static constexpr AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_FP8E4M3 = []() {
        return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                       AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    }();

    static constexpr AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_BF16 = []() {
        return AscendC::Reg::CastTrait{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                       AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    }();
};

} // namespace NsQuantMaxV2
#endif
