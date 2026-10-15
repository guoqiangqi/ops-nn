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
 * \file qbmm_x2_pergroup_common.h
 * \brief Shared MC62 X2 per-group event IDs, layout and Cube/Vector synchronization.
 */
#pragma once

#include "../quant_batch_matmul_v3_base.h"
#include "cmct/utils/quant_batch_matmul_constant.h"
#include "utils/std/algorithm.h"
#include "quant_batch_matmul_v3_tiling_data.h"

// Older MC62 SDKs do not define the repository's fusion-only feature macro.
// Prefer the SDK value when available; 5102 is the known coupled Cube/Vector target.
#if defined(__CUBE_VECTOR_FUSION_ONLY__)
#define X2PG_CV_FUSION_ONLY __CUBE_VECTOR_FUSION_ONLY__
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define X2PG_CV_FUSION_ONLY 1
#else
#define X2PG_CV_FUSION_ONLY 0
#endif

namespace QuantBatchMatmulV3 {
using namespace AscendC;
using Cmct::Gemm::QuantBatchMatmul::NON_FINAL_ACCUMULATION;
using Cmct::Gemm::QuantBatchMatmul::FINAL_ACCUMULATION;


// ---------------------------------------------------------------------------------------------
// Ring + handshake constants shared by both sides (derived identically on AIC and AIV so the
// fixed slot addressing can never drift apart, design doc D6).
// ---------------------------------------------------------------------------------------------
#if X2PG_CV_FUSION_ONLY
// TQueSync uses in-core event IDs (0..7), unlike CrossCoreFlag.
// MTE2_FIX/FIX_MTE2 IDs 0/1 already belong to the L1 scale slots; SDK IDs 6/7 are reserved.
constexpr uint16_t X2PG_VEC2CUBE_FLAG = 2;   // V -> FIX: UB slot free, IDs 2/3
constexpr uint16_t X2PG_CUBE2VEC_FLAG = 4;   // FIX -> MTE2: fresh P_g, IDs 4/5
static_assert(X2PG_VEC2CUBE_FLAG >= 2 && X2PG_VEC2CUBE_FLAG + 1 < 6 &&
              X2PG_CUBE2VEC_FLAG >= 2 && X2PG_CUBE2VEC_FLAG + 1 < 6,
              "fusion ring events must avoid scale IDs 0/1 and SDK-reserved IDs 6/7");
#else
constexpr uint16_t X2PG_VEC2CUBE_FLAG = 8;   // AIV -> AIC: slot free to overwrite (coding plan P9)
constexpr uint16_t X2PG_CUBE2VEC_FLAG = 10;  // AIC -> AIV: fresh P_g in slot
#endif
constexpr uint32_t X2PG_DEPTH = 2;           // ring slots per core; slot parity (g & 1) assumes 2

// In-core HardEvent IDs for the L1, scale, L0 and L0C buffers.
constexpr uint8_t X2PG_L1_BUF_0 = 0;      // MTE1_MTE2 / MTE2_MTE1
constexpr uint8_t X2PG_L1_BUF_1 = 1;
constexpr uint8_t X2PG_SCALE_SLOT_0 = 0;  // FIX_MTE2 / MTE2_FIX
constexpr uint8_t X2PG_SCALE_SLOT_1 = 1;
constexpr uint8_t X2PG_L0_HALF_0 = 0;     // logical L0 slot / MTE1_M id
constexpr uint8_t X2PG_L0_HALF_1 = 1;
// TPipe pre-sets and drains M_MTE1 IDs 0/1/2. Same offset as block_mmad_pertile.
constexpr uint8_t X2PG_L0_REUSE_EVENT_BASE = 3; // M_MTE1 IDs 3/4; memory slot indices stay 0/1.
static_assert(X2PG_L0_REUSE_EVENT_BASE >= 3 && X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1 < 6,
              "L0 reuse events must avoid TPipe IDs 0/1/2 and SDK-reserved IDs 6/7");
constexpr uint8_t X2PG_L0C_HALF_0 = 0;    // FIX_M / M_FIX
constexpr uint8_t X2PG_L0C_HALF_1 = 1;

constexpr uint32_t X2PG_L0_SPLIT = 2;     // M0 = baseM / 2; must equal host X2_PERGROUP_L0_M_SPLIT
constexpr uint32_t X2PG_BLOCK_CUBE = 16;  // fractal m0 / n1 / transposed-LoadData step base
constexpr uint32_t X2PG_B8_MIN_STEP = 2;  // two K16 blocks become one K32 L0B row (int8 transpose)
constexpr uint32_t X2PG_C0_BYTES = 32;    // K0_INT8 = AuxGetC0Size<int8_t>() for A/B

static_assert(X2PG_DEPTH == 2, "per-group ring slot parity (g & 1) assumes a depth-2 ring");

// MC62 direct L0C -> UB, row-major output; dstStride is in destination elements.
constexpr AscendC::FixpipeConfig X2PG_FIX_TO_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

// Fusion-only additions: synchronization adaptation.
// Repository pattern: conv3d_backprop_input_v2/.../impl/conv_bp_input_sub_func_sync.h,
// CvCrossCoreSet/CvCrossCoreWait.  Keep the producer/consumer protocol identical in both modes.
// A separated MIX launch synchronizes the AIC and AIV task streams through CrossCoreFlag.
// On fusion-only devices one scalar program drives both pipelines, so the same dependency becomes
// an in-core TQueSync between the producer and consumer pipes.
template <pipe_t SRC_PIPE, pipe_t DST_PIPE>
__aicore__ inline void X2pgSetCvFlag(uint16_t flagId)
{
#if X2PG_CV_FUSION_ONLY
    AscendC::TQueSync<SRC_PIPE, DST_PIPE> sync;
    sync.SetFlag(flagId);
#endif
}

template <pipe_t SRC_PIPE, pipe_t DST_PIPE>
__aicore__ inline void X2pgWaitCvFlag(uint16_t flagId)
{
#if X2PG_CV_FUSION_ONLY
    AscendC::TQueSync<SRC_PIPE, DST_PIPE> sync;
    sync.WaitFlag(flagId);
#endif
}

} // namespace QuantBatchMatmulV3
