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
// Host includes only the X2 decision rules; kernel includes the full utilities.
// Separate guards permit Host and kernel CPU tests in the same translation unit.
#if defined(QBMM_X2_PERGROUP_TILING_ONLY)
#include <cstdint>
#else
#include "common_utils.h"
#include "quant_batch_matmul_constant.h"
#endif

#ifndef CMCT_X2_PERGROUP_REUSE_RULES_H
#define CMCT_X2_PERGROUP_REUSE_RULES_H
namespace Cmct {
namespace Gemm {
namespace QuantBatchMatmul {
// Shared qualification for X2 per-group resident reuse. No serialized tiling fields.
enum class X2PerGroupReuseMode : uint8_t {
    NONE,
    B_FULL_LOAD,
    BROADCAST_REUSE,
};

struct X2PerGroupReuseParams {
    uint64_t m, n, k, baseM, baseN, groupSizeK;
    uint64_t batchA, batchB, batchC, coreCount, l1Size, kL1;
    uint64_t weightC0, elementsPerByte;
    bool transB;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline uint64_t X2ReuseCeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0UL);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline uint64_t X2ReuseAlign(uint64_t value, uint64_t alignment)
{
    return X2ReuseCeilDiv(value, alignment) * alignment;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline X2PerGroupReuseMode SelectX2PerGroupReuseMode(const X2PerGroupReuseParams& p)
{
    if (p.m == 0UL || p.n == 0UL || p.k == 0UL || p.baseM == 0UL || p.baseN == 0UL ||
        p.groupSizeK == 0UL || p.batchC == 0UL || p.coreCount == 0UL ||
        (p.elementsPerByte != 1UL && p.elementsPerByte != 2UL) || p.weightC0 == 0UL ||
        p.kL1 < p.k || p.n > 0xFFFFFFFFUL / sizeof(uint64_t)) {
        return X2PerGroupReuseMode::NONE;
    }
    const uint64_t mCount = X2ReuseCeilDiv(p.m, p.baseM);
    const uint64_t nCount = X2ReuseCeilDiv(p.n, p.baseN);
    const uint64_t aPanelBytes = X2ReuseAlign(p.baseM, 16UL) * X2ReuseAlign(p.k, 32UL);
    const uint64_t bBytes = X2ReuseCeilDiv(
        X2ReuseAlign(p.baseN, p.transB ? 16UL : p.weightC0) * X2ReuseAlign(p.k, p.weightC0),
        p.elementsPerByte);
    const uint64_t scaleBytes = X2ReuseCeilDiv(p.k, p.groupSizeK) *
        X2ReuseAlign(p.baseN, 16UL) * sizeof(uint64_t);
    const uint64_t allABytes = X2ReuseAlign(p.m, 16UL) * X2ReuseAlign(p.k, 32UL);
    if (p.batchC == 1UL && (mCount == 2UL || mCount == 4UL) && nCount >= p.coreCount &&
        allABytes <= 256UL * 1024UL && bBytes >= allABytes &&
        X2ReuseAlign(allABytes + bBytes + scaleBytes, 32UL) <= p.l1Size) {
        return X2PerGroupReuseMode::B_FULL_LOAD;
    }
    if (p.batchC <= 1UL || (p.batchA >= p.batchC && p.batchB >= p.batchC)) {
        return X2PerGroupReuseMode::NONE;
    }
    const uint64_t spatialTiles = mCount * nCount;
    const uint64_t groupsForCores = X2ReuseCeilDiv(p.coreCount, spatialTiles);
    const uint64_t groupsPerSpatial = p.batchC < groupsForCores ? p.batchC : groupsForCores;
    const uint64_t scaleOffset = X2ReuseAlign(X2ReuseAlign(aPanelBytes, 32UL) + bBytes, 32UL);
    if (X2ReuseCeilDiv(p.batchC, groupsPerSpatial) > 1UL &&
        X2ReuseAlign(scaleOffset + scaleBytes, 32UL) <= p.l1Size) {
        return X2PerGroupReuseMode::BROADCAST_REUSE;
    }
    return X2PerGroupReuseMode::NONE;
}

} // namespace QuantBatchMatmul
} // namespace Gemm
} // namespace Cmct
#endif

#if !defined(QBMM_X2_PERGROUP_TILING_ONLY) && !defined(CMCT_X2_PERGROUP_KERNEL_UTILS_H)
#define CMCT_X2_PERGROUP_KERNEL_UTILS_H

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

// MC62-only coupled two-batch protocol: one scalar issues Cube and Vector work.
// On 5102, FIX and V exchange readiness/credits directly. Other architectures
// retain the MTE2 control relay without moving group data through GM.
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

// All three stages must select the same UB layout and handshake granularity.
// Pair reduction reuses the 14*T UB budget; no serialized tiling field changes.
__aicore__ inline bool QbmmX2PerGroupUsePairReduction(const QbmmX2PerGroupTiling& tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    return tiling.matmulTiling.dbL0C == QBMM_X2_PERGROUP_RING_DEPTH &&
        tiling.params.groupSizeK != 0UL && tiling.matmulTiling.k > tiling.params.groupSizeK;
#else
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


#endif // CMCT_X2_PERGROUP_KERNEL_UTILS_H
