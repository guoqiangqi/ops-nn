/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_tiling_data.h
 * \brief Tiling data layout shared by the host tiling function and the arch35 kernel of
 *        grouped_matmul_situ_quant.
 *
 * Layout (three logical sections, one struct so a single memcpy moves it to GM):
 *   gmm : mirrors Blaze::Gemm::Kernel::GemmUniversal(fixpipe-quant)::GMMTiling fields.
 *   pre : optional INT4->INT8 weight preprocessing + workspace section offsets.
 *   dsq : stage-2 Situ activation + per-row dynamic quant (K3 kernel port).
 */
#pragma once

#include <cstdint>

namespace GMSQ {

#pragma pack(push, 8)
// Stage-1 Blaze GMM tiling. Field order and semantics follow the GMMTiling
// struct of kernel_qgmm_mix_fixpipe_quant.h; the kernel copies them into
// Params.gmmParams verbatim.
struct GmsqGmmTiling {
    uint32_t groupNum = 0;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    // K elements sharing one [N] scale vector; for per-channel (KGroupCount=1)
    // this is the full k so quantGroupNum degenerates to 1.
    uint32_t quantGroupSize = 0;
    uint32_t quantMode = 0; // 0x2 = PERCHANNEL_MODE (see Blaze::Gemm::QuantMode)
    uint32_t kAL1 = 0;
    uint32_t kBL1 = 0;
    uint32_t nBufferNum = 2;
    uint8_t dbL0C = 0;
    uint8_t groupListType = 0; // 0 = offset, 1 = length(count)
    uint8_t reserved[2] = {0};
};

// Stage-1 MXFP8 x MXFP4 weight-prologue GMM tiling.  The field set is the
// public contract of ops-tensor BlockSchedulerWqgmmNResplit.  Keeping it next
// to (rather than overloading) GmsqGmmTiling makes the existing integer path
// byte-for-byte unchanged.
struct GmsqMxGmmTiling {
    uint32_t groupNum = 0;
    uint32_t coreNum = 0;
    uint64_t kSize = 0;
    uint64_t nSize = 0;
    uint8_t cubeNumBlocksN = 0;
    uint8_t reserved0[3] = {0};
    uint32_t mainBlockSize = 0;
    uint64_t mainBlockCount = 0;
    uint16_t firstTailBlockSize = 0;
    uint16_t secondTailBlockSize = 0;
    uint16_t firstTailBlockCount = 0;
    uint16_t secondTailBlockCount = 0;
    uint16_t baseM = 0;
    uint16_t reserved1 = 0;
    uint32_t groupListType = 0;
    uint32_t hasBias = 0;
};

// Optional stage-0 preprocessing + user workspace section bookkeeping. All
// offsets are relative to the user workspace returned by GetUserWorkspace().
struct GmsqPreprocessParams {
    uint32_t coreNum = 0;  // AIC count (blockDim of the mixed kernel)
    uint32_t aivNum = 0;   // AIV count (stage-2 worker pool)
    uint32_t usedCoreNum = 0; // min(totalM, aivNum): stage-2 active cores
    // 1 when weight is already standard INT8 C0=32 NZ. In that mode stage-0
    // is skipped and expandedWeightOffsetBytes is unused.
    uint32_t weightPreExpanded = 0;
    // 0: integer INT8 x INT4/INT8 path; 1: MXFP8 x MXFP4 path.
    uint32_t gmmMode = 0;
    uint64_t expandedWeightOffsetBytes = 0;
    uint64_t tileWorkspaceOffsetBytes = 0;
    uint64_t gmmOutOffsetBytes = 0;
    uint64_t userWorkspaceSizeBytes = 0;
};

// Stage-2 (K3 port) fields. inputWidth is the GMM output width N (Situ treats
// it as 2H), outputWidth is N/2 (H).
struct GmsqDsqTiling {
    uint32_t rowLen = 0;       // totalM
    uint32_t inputWidth = 0;   // N (= 2H)
    uint32_t outputWidth = 0;  // N/2 (= H)
    uint32_t activateLeft = 1;
    uint32_t usedCoreNum = 0;
    float beta = 4.0f;
    float linearBeta = 25.0f;
};

struct GroupedMatmulSituQuantTilingData {
    GmsqGmmTiling gmm;
    GmsqMxGmmTiling mxGmm;
    GmsqPreprocessParams pre;
    GmsqDsqTiling dsq;
};
#pragma pack(pop)

} // namespace GMSQ
