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

// Independent ablation switches. Full-K L1 storage and batched scale loads
// are unchanged. Override with -D or edit these defaults, then rebuild.
//   MTE2_SEGMENTED=0: copy complete-K A/B once per output tile.
//   MTE2_SEGMENTED=1: prefetch A/B segments of MTE2_BASEK_COUNT * baseK.
//   L0_CROSS_GROUP=0: restart L0A/L0B ping/pong at slot 0 for every group.
//   L0_CROSS_GROUP=1: alternate continuously across groups/output tiles.
// Comparison matrix (SEGMENTED, CROSS_GROUP, BASEK_COUNT):
//   complete K + old L0 phase:        (0, 0, 4)
//   complete K + continuous L0 phase: (0, 1, 4)
//   4 * baseK + continuous L0 phase:  (1, 1, 4)
// BASEK_COUNT is ignored when SEGMENTED=0. Existing defaults are preserved.
#ifndef QBMM_X2_PERGROUP_MTE2_SEGMENTED
#define QBMM_X2_PERGROUP_MTE2_SEGMENTED 0
#endif

#ifndef QBMM_X2_PERGROUP_L0_CROSS_GROUP
#define QBMM_X2_PERGROUP_L0_CROSS_GROUP 1
#endif

#if (QBMM_X2_PERGROUP_MTE2_SEGMENTED != 0) && (QBMM_X2_PERGROUP_MTE2_SEGMENTED != 1)
#error "QBMM_X2_PERGROUP_MTE2_SEGMENTED must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_L0_CROSS_GROUP != 0) && (QBMM_X2_PERGROUP_L0_CROSS_GROUP != 1)
#error "QBMM_X2_PERGROUP_L0_CROSS_GROUP must be 0 or 1"
#endif

// Full-K resident A8W4 path only, when MTE2_SEGMENTED=1: issue a segment per
// 1, 2 or 4 baseK blocks, and prefetch the next segment before consuming
// the current one. This does not change the complete-K L1 allocation,
// MMAD's baseK, quant-group boundaries, or the batched scale load.
// Override with -D or edit the default here; rebuild the kernel for each run.
#ifndef QBMM_X2_PERGROUP_MTE2_BASEK_COUNT
#define QBMM_X2_PERGROUP_MTE2_BASEK_COUNT 1
#endif

#if (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 1) && (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 2) && \
    (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 4)
#error "QBMM_X2_PERGROUP_MTE2_BASEK_COUNT must be 1, 2 or 4"
#endif

// Profiling-only work switches. Keep them numeric (0 or 1) so the disabled
// instructions are removed at compile time while the original loop and event
// choreography remains in place.
//
// QBMM_X2_PERGROUP_PROFILE_AIC_WORK is retained as a compatibility/default
// umbrella. MTE2/MTE1/MMAD/FIXPIPE inherit it unless explicitly overridden;
// the A/B/scale leaves inherit PROFILE_AIC_MTE2 unless overridden themselves.
// Define overrides before including this header, pass -D, or edit defaults.
//
//   PROFILE_AIC_MTE2     GM -> L1 umbrella for A, B and scale
//     PROFILE_AIC_MTE2_A      A GM -> L1 ND2NZ copy
//     PROFILE_AIC_MTE2_B      B GM -> L1 copy
//     PROFILE_AIC_MTE2_SCALE  Scale GM -> L1 copy/initialization
//   PROFILE_AIC_MTE1     L1 -> L0A/L0B LoadData
//   PROFILE_AIC_MMAD     Cube Mmad
//   PROFILE_AIC_FIXPIPE  L0C -> UB Fixpipe
//
// To disable one stage, keep the umbrella at 1 and override that stage to 0.
// To run one stage alone, set the umbrella to 0 and override that stage to 1.
// Set the umbrella to 0 with no overrides for synchronization/control only.
//
// All Wait/Set events, CV handshakes and loop control remain enabled in every
// combination. AIV work is controlled independently below. Any combination
// other than all six leaf stage switches being 1 is profiling-only and produces
// intentionally invalid output.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIC_WORK 1
#endif

#ifndef PROFILE_AIC_MTE2
#define PROFILE_AIC_MTE2 QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif

// Keep PROFILE_AIC_MTE2 as the compatibility umbrella. Define any child
// explicitly to override only that MTE2 data path for profiling.
#ifndef PROFILE_AIC_MTE2_A
#define PROFILE_AIC_MTE2_A PROFILE_AIC_MTE2
#endif

#ifndef PROFILE_AIC_MTE2_B
#define PROFILE_AIC_MTE2_B PROFILE_AIC_MTE2
#endif

#ifndef PROFILE_AIC_MTE2_SCALE
#define PROFILE_AIC_MTE2_SCALE PROFILE_AIC_MTE2
#endif

#ifndef PROFILE_AIC_MTE1
#define PROFILE_AIC_MTE1 QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif

#ifndef PROFILE_AIC_MMAD
#define PROFILE_AIC_MMAD QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif

#ifndef PROFILE_AIC_FIXPIPE
#define PROFILE_AIC_FIXPIPE QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIV_WORK 1
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_WORK must be 0 or 1"
#endif

#if (PROFILE_AIC_MTE2 != 0) && (PROFILE_AIC_MTE2 != 1)
#error "PROFILE_AIC_MTE2 must be 0 or 1"
#endif

#if (PROFILE_AIC_MTE2_A != 0) && (PROFILE_AIC_MTE2_A != 1)
#error "PROFILE_AIC_MTE2_A must be 0 or 1"
#endif

#if (PROFILE_AIC_MTE2_B != 0) && (PROFILE_AIC_MTE2_B != 1)
#error "PROFILE_AIC_MTE2_B must be 0 or 1"
#endif

#if (PROFILE_AIC_MTE2_SCALE != 0) && (PROFILE_AIC_MTE2_SCALE != 1)
#error "PROFILE_AIC_MTE2_SCALE must be 0 or 1"
#endif

#if (PROFILE_AIC_MTE1 != 0) && (PROFILE_AIC_MTE1 != 1)
#error "PROFILE_AIC_MTE1 must be 0 or 1"
#endif

#if (PROFILE_AIC_MMAD != 0) && (PROFILE_AIC_MMAD != 1)
#error "PROFILE_AIC_MMAD must be 0 or 1"
#endif

#if (PROFILE_AIC_FIXPIPE != 0) && (PROFILE_AIC_FIXPIPE != 1)
#error "PROFILE_AIC_FIXPIPE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_WORK != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_WORK != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_WORK must be 0 or 1"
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

// MC62-only coupled two-slot protocol: one scalar issues Cube and Vector work.
// MTE2 is also the control relay for direct UB: FIX -> MTE2 -> V for readiness,
// V -> MTE2 -> FIX for credits. It does not move group data in the UB backend.
// In-core TQueSync IDs: scale owns 0/1; SDK reserves 6/7.
constexpr uint16_t QBMM_X2_PERGROUP_VEC2CUBE_FLAG = 2U;
constexpr uint16_t QBMM_X2_PERGROUP_CUBE2VEC_FLAG = 4U;
static_assert(QBMM_X2_PERGROUP_VEC2CUBE_FLAG >= 2U &&
                  QBMM_X2_PERGROUP_CUBE2VEC_FLAG + 1U < 6U,
              "fusion ring events must avoid scale IDs 0/1 and SDK IDs 6/7");
constexpr uint8_t QBMM_X2_PERGROUP_RING_DEPTH = 2U;

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void QbmmX2PerGroupSetCvFlag(uint16_t flagId)
{
    AscendC::TQueSync<SrcPipe, DstPipe> sync;
    sync.SetFlag(flagId);
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void QbmmX2PerGroupWaitCvFlag(uint16_t flagId)
{
    AscendC::TQueSync<SrcPipe, DstPipe> sync;
    sync.WaitFlag(flagId);
}

struct QbmmX2PerGroupArguments {
    GM_ADDR x1{nullptr};
    GM_ADDR x2{nullptr};
    GM_ADDR scale{nullptr};
    GM_ADDR bias{nullptr};
    GM_ADDR y{nullptr};
};

// Internal CMCT parameters, deliberately independent of the operator's serialized tiling ABI.
struct QbmmX2PerGroupMatmulParams {
    uint64_t m{0}, n{0}, k{0};
    uint32_t baseM{0}, baseN{0}, baseK{0};
    uint32_t kAL1{0}, kBL1{0};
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

