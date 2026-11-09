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

// ---------------------------------------------------------------------------
// B1 experiment arm switches (diagnostic builds; production = all 0).
//   QMV2_ARM_DG1_4_OFF: dynamic tensor falls back to computing loop/tail/tile
//                       counts in-kernel instead of consuming the 8 host
//                       schedule fields (DG1-4 on/off attribution arm).
//   QMV2_ARM_EPI_FRONT : move MergeAmax/EmitYScale ahead of Process<true> so
//                       the epilogue lands inside the pass2 seed window
//                       (EPI arm).
//   QMV2_ARM_NO_TAIL   : skip MergeAmax/EmitYScale entirely (de-tail arm;
//                       measures the drain shadow directly as DeltaS).
// ---------------------------------------------------------------------------
#ifndef QMV2_ARM_DG1_4_OFF
#define QMV2_ARM_DG1_4_OFF 0
#endif
#ifndef QMV2_ARM_EPI_FRONT
#define QMV2_ARM_EPI_FRONT 0
#endif
#ifndef QMV2_ARM_NO_TAIL
#define QMV2_ARM_NO_TAIL 0
#endif
// ---------------------------------------------------------------------------
// B2 E1 scalar-injection diagnostic (dose in FADD iterations; 0 = off).
// Injects a serially-dependent scalar chain into dynamic pass2 to measure
// dWall/dScal (M1 vs M2 verdict). Tiles/bytes unchanged.
// ---------------------------------------------------------------------------
#ifndef QMV2_INJECT_ITERS
#define QMV2_INJECT_ITERS 0
#endif

namespace NsQuantMaxV2 {
using namespace AscendC;
using namespace Ops::Base;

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
