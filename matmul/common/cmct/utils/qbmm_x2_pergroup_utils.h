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
#include "common_utils.h"
#include "quant_batch_matmul_constant.h"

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
// On 5102, FIX and V exchange readiness/credits directly. Other architectures
// retain the MTE2 control relay without moving group data through GM.
// In-core TQueSync IDs: scale owns 0/1; SDK reserves 6/7.
constexpr uint16_t QBMM_X2_PERGROUP_VEC2CUBE_FLAG = 2U;
constexpr uint16_t QBMM_X2_PERGROUP_CUBE2VEC_FLAG = 4U;
static_assert(QBMM_X2_PERGROUP_VEC2CUBE_FLAG >= 2U &&
                  QBMM_X2_PERGROUP_CUBE2VEC_FLAG + 1U < 6U,
              "fusion ring events must avoid scale IDs 0/1 and SDK IDs 6/7");
constexpr uint8_t QBMM_X2_PERGROUP_RING_DEPTH = 2U;

// Internal spatial-window limits; neither changes the serialized tiling ABI.
constexpr uint32_t QBMM_X2_PERGROUP_MAX_WINDOW_M = 4U;
constexpr uint64_t QBMM_X2_PERGROUP_WINDOW_CAST_ELEMENTS = 4096UL;
// MC62 reports 248 KiB usable UB. Also cap by the SDK capacity at selection.
constexpr uint64_t QBMM_X2_PERGROUP_WINDOW_UB_BYTES = 248UL * 1024UL;

__aicore__ inline uint64_t QbmmX2PerGroupWindowUbBytes(
    uint64_t tileElements, uint32_t baseN, uint32_t windowM, bool hasBias)
{
    const uint64_t castElements = QbmmX2PerGroupMin(tileElements, QBMM_X2_PERGROUP_WINDOW_CAST_ELEMENTS);
    // Two FP16 group slots, W ordered FP32 sums, bounded FP32 scratch,
    // one independent FP16 output and an optional FP32 bias row.
    return tileElements * (6UL + 4UL * windowM) + castElements * sizeof(float) +
           (hasBias ? static_cast<uint64_t>(baseN) * sizeof(float) : 0UL);
}

// Use the same route on both endpoints, including initial/final credits.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
constexpr pipe_t QBMM_X2_PERGROUP_RING_VECTOR_PIPE = PIPE_V;
#else
constexpr pipe_t QBMM_X2_PERGROUP_RING_VECTOR_PIPE = PIPE_MTE2;
#endif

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

