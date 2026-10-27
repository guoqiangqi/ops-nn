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
 * \file qbmm_x2_pergroup_utils.h
 * \brief Shared X2 per-group tile types, weight traits and L0C resource count.
 */
#pragma once
#include "common_utils.h"
#include "qbmm_x2_pergroup_load_mode.h"

namespace Cmct {
namespace Gemm {
using QbmmX2PerGroupOutputTensor = AscendC::LocalTensor<half>;

// Explicit integer comparisons avoid SDK-dependent AscendC::Std min/max APIs.
__aicore__ inline uint64_t QbmmX2PerGroupMin(uint64_t lhs, uint64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline uint64_t QbmmX2PerGroupMax(uint64_t lhs, uint64_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}

// L0C resource count is independent of the GroupPipeline UB credit depth.
constexpr uint8_t QBMM_X2_PERGROUP_L0C_BUFFER_COUNT = 2U;

struct QbmmX2PerGroupTile {
    uint64_t batchA;
    uint64_t batchB;
    uint64_t batchC;
    uint64_t mOffset;
    uint64_t nOffset;
    uint32_t actualM;
    uint32_t actualN;
};

// Count logical elements separately from physical bytes (int4b_t is not a byte-sized weight).
template <class T> struct X2PerGroupWeightTraits;
template <> struct X2PerGroupWeightTraits<int8_t> {
    using BType = int8_t;
    static constexpr uint64_t ELEMENTS_PER_BYTE = 1;
    static constexpr uint64_t C0 = 32;
    static constexpr uint64_t TRANSPOSE_STEP = 2;
};
template <> struct X2PerGroupWeightTraits<AscendC::int4b_t> {
    using BType = AscendC::int4b_t;
    static constexpr uint64_t ELEMENTS_PER_BYTE = 2;
    static constexpr uint64_t C0 = 64;
    static constexpr uint64_t TRANSPOSE_STEP = 4;
};

} // namespace Gemm
} // namespace Cmct
