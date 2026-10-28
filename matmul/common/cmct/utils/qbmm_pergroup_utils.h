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
 * \file qbmm_pergroup_utils.h
 * \brief Shared X2 per-group tile types, weight traits and UB ring constants.
 */
#pragma once
#include "common_utils.h"
#include "qbmm_pergroup_load_mode.h"

namespace Cmct {
namespace Gemm {
using QbmmX2PerGroupOutputTensor = AscendC::LocalTensor<half>;

constexpr uint8_t QBMM_X2_PERGROUP_UB_RING_DEPTH = 2U;
constexpr uint8_t QBMM_X2_PERGROUP_GROUPS_PER_BATCH = 2U;
constexpr uint8_t QBMM_X2_PERGROUP_PAIR_RESULT_SLOTS =
    QBMM_X2_PERGROUP_UB_RING_DEPTH * QBMM_X2_PERGROUP_GROUPS_PER_BATCH;
// Scale uses IDs 0/1; IDs 6/7 are reserved by the SDK.
constexpr uint16_t QBMM_X2_PERGROUP_VEC2CUBE_FLAG = 2U;
constexpr uint16_t QBMM_X2_PERGROUP_CUBE2VEC_FLAG = 4U;
static_assert(QBMM_X2_PERGROUP_UB_RING_DEPTH > 0U && QBMM_X2_PERGROUP_VEC2CUBE_FLAG >= 2U &&
              QBMM_X2_PERGROUP_VEC2CUBE_FLAG + QBMM_X2_PERGROUP_UB_RING_DEPTH <= QBMM_X2_PERGROUP_CUBE2VEC_FLAG &&
              QBMM_X2_PERGROUP_CUBE2VEC_FLAG + QBMM_X2_PERGROUP_UB_RING_DEPTH <= 6U,
              "fusion ring events must avoid scale IDs 0/1 and SDK IDs 6/7");
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
constexpr pipe_t QBMM_X2_PERGROUP_VECTOR_PIPE = PIPE_V;
#else
constexpr pipe_t QBMM_X2_PERGROUP_VECTOR_PIPE = PIPE_MTE2;
#endif

__aicore__ inline uint8_t QbmmX2PerGroupCreditSlot(uint64_t group, bool pairReduction)
{
    const uint64_t batch = pairReduction ? group / QBMM_X2_PERGROUP_GROUPS_PER_BATCH : group;
    return static_cast<uint8_t>(batch % QBMM_X2_PERGROUP_UB_RING_DEPTH);
}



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
