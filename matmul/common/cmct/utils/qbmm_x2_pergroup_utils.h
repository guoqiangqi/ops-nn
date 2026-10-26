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
 * \brief Shared MC62 X2 per-group parameters, weight traits and UB-slot synchronization.
 */
#pragma once
#include "qbmm_x2_pergroup_config.h"
#include "common_utils.h"
#include "quant_batch_matmul_constant.h"

#if QBMM_X2_PERGROUP_DIRECT_FIX_V && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define QBMM_X2_PERGROUP_USE_DIRECT_FIX_V 1
#else
#define QBMM_X2_PERGROUP_USE_DIRECT_FIX_V 0
#endif

namespace Cmct {
namespace Gemm {
// The target 5102 SDK exposes this config and the LocalTensor + L1 scale
// overload through FixpipeParamsArch3510 (FixpipeParamsC310 derives from it).
constexpr AscendC::FixpipeConfig QBMM_X2_PERGROUP_ROW_MAJOR_UB = {
    AscendC::CO2Layout::ROW_MAJOR, true};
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

// MC62-only coupled UB-ring protocol: one scalar issues Cube and Vector work.
// The established path activates two slots; the no-bias M128 path activates
// one complete-M slot while retaining the same ownership protocol.
// MTE2 is also the control relay for direct UB: FIX -> MTE2 -> V for readiness,
// V -> MTE2 -> FIX for credits. It does not move group data in the UB backend.
// In-core TQueSync IDs: scale owns 0/1; SDK reserves 6/7.
constexpr uint16_t QBMM_X2_PERGROUP_VEC2CUBE_FLAG = 2U;
constexpr uint16_t QBMM_X2_PERGROUP_CUBE2VEC_FLAG = 4U;
static_assert(QBMM_X2_PERGROUP_VEC2CUBE_FLAG >= 2U &&
                  QBMM_X2_PERGROUP_CUBE2VEC_FLAG + 1U < 6U,
              "fusion ring events must avoid scale IDs 0/1 and SDK IDs 6/7");
constexpr uint8_t QBMM_X2_PERGROUP_RING_DEPTH = 2U;
constexpr uint8_t QBMM_X2_PERGROUP_GROUPS_PER_BATCH = 2U;
constexpr uint8_t QBMM_X2_PERGROUP_PAIR_RESULT_SLOTS =
    QBMM_X2_PERGROUP_RING_DEPTH * QBMM_X2_PERGROUP_GROUPS_PER_BATCH;
// Four FP16 group results + one FP32 accumulator + one FP16 output consume
// at most 14 bytes per element. 16K elements therefore fit in the 248 KiB UB
// together with the optional per-N bias buffers.
constexpr uint64_t QBMM_X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS = 16UL * 1024UL;

// Use the same route on both endpoints, including initial/final credits.
#if QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
constexpr pipe_t QBMM_X2_PERGROUP_RING_VECTOR_PIPE = PIPE_V;
#else
constexpr pipe_t QBMM_X2_PERGROUP_RING_VECTOR_PIPE = PIPE_MTE2;
#endif

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void QbmmX2PerGroupSetCvFlag(uint16_t flagId)
{
#if QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC
    (void)flagId;
#else
    AscendC::TQueSync<SrcPipe, DstPipe> sync;
    sync.SetFlag(flagId);
#endif
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void QbmmX2PerGroupWaitCvFlag(uint16_t flagId)
{
#if QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC
    (void)flagId;
#else
    AscendC::TQueSync<SrcPipe, DstPipe> sync;
    sync.WaitFlag(flagId);
#endif
}

// Internal CMCT parameters, deliberately independent of the operator's serialized tiling ABI.
struct QbmmX2PerGroupMatmulParams {
    uint64_t m{0}, n{0}, k{0};
    uint32_t baseM{0}, baseN{0}, baseK{0};
    uint32_t kAL1{0}, kBL1{0};
    // Per-group reuses BasicAPICubeTiling::scaleKL1 as the number of resident
    // quant-group Scale rows. It can cover one input K window or all groups.
    uint32_t scaleKL1{1};
    uint8_t dbL0C{1};
};

struct QbmmX2PerGroupDataParams {
    uint64_t batchA1{1}, batchA2{1}, batchA3{1}, batchA4{1};
    uint64_t batchB1{1}, batchB2{1}, batchB3{1}, batchB4{1};
    uint64_t batchC1{1}, batchC2{1}, batchC3{1}, batchC4{1};
    uint64_t batchC{1};
    uint64_t groupSizeK{0};
    uint32_t biasThreeDim{0};
};

struct QbmmX2PerGroupTiling {
    QbmmX2PerGroupMatmulParams matmulTiling;
    QbmmX2PerGroupDataParams params;
};

// Host tiling enforces the same M*N bound. Keeping the final selection here
// makes Cube, FixPipe and Vector choose one UB ownership protocol without
// changing the serialized tiling ABI.
__aicore__ inline bool QbmmX2PerGroupUsePairReduction(const QbmmX2PerGroupTiling& tiling)
{
#if QBMM_X2_PERGROUP_PAIR_REDUCTION && QBMM_X2_PERGROUP_EARLY_RING_RELEASE && \
    defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    const uint64_t groupCount = tiling.params.groupSizeK == 0UL ? 0UL :
        (tiling.matmulTiling.k + tiling.params.groupSizeK - 1UL) / tiling.params.groupSizeK;
    const uint64_t tileElements = static_cast<uint64_t>(tiling.matmulTiling.baseM) *
                                  tiling.matmulTiling.baseN;
    return tiling.matmulTiling.dbL0C == QBMM_X2_PERGROUP_RING_DEPTH &&
           groupCount >= QBMM_X2_PERGROUP_PAIR_REDUCTION_MIN_GROUP_COUNT &&
           tileElements <= QBMM_X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS;
#else
    (void)tiling;
    return false;
#endif
}

__aicore__ inline uint8_t QbmmX2PerGroupBatchSlot(uint64_t group)
{
    return static_cast<uint8_t>((group / QBMM_X2_PERGROUP_GROUPS_PER_BATCH) & 1UL);
}

__aicore__ inline uint8_t QbmmX2PerGroupPairResultSlot(uint64_t group)
{
    return static_cast<uint8_t>(group % QBMM_X2_PERGROUP_PAIR_RESULT_SLOTS);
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

__aicore__ inline uint64_t QbmmX2PerGroupBatchOffset(
    uint64_t batchC, const QbmmX2PerGroupDataParams& p, bool isA)
{
    const uint64_t c4 = batchC % p.batchC4;
    batchC /= p.batchC4;
    const uint64_t c3 = batchC % p.batchC3;
    batchC /= p.batchC3;
    const uint64_t c2 = batchC % p.batchC2;
    const uint64_t c1 = batchC / p.batchC2;
    const uint64_t dims[4] = {isA ? p.batchA1 : p.batchB1, isA ? p.batchA2 : p.batchB2,
                              isA ? p.batchA3 : p.batchB3, isA ? p.batchA4 : p.batchB4};
    const uint64_t coords[4] = {c1, c2, c3, c4};
    uint64_t offset = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        offset = offset * dims[i] + (dims[i] == 1 ? 0 : coords[i]);
    }
    return offset;
}

} // namespace Gemm
} // namespace Cmct

