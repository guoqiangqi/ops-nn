/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file qbmm_x2_pergroup_a8w4.h
 * \brief A8W4 X2 per-group kernel composition for 1952.
 */
#pragma once

#include "../../quant_batch_matmul_v3_base.h"
#include "../quant_batch_matmul_v3_tiling_data.h"

// A8W4-only backend switch. The Host keeps the GM-ring workspace reservation
// so switching to 0 for device A/B comparison requires no tiling/ABI change.
#ifndef QBMM_X2PG_A8W4_DIRECT_UB
#define QBMM_X2PG_A8W4_DIRECT_UB 1
#endif
#if QBMM_X2PG_A8W4_DIRECT_UB != 0 && QBMM_X2PG_A8W4_DIRECT_UB != 1
#error "QBMM_X2PG_A8W4_DIRECT_UB must be 0 or 1"
#endif

namespace QuantBatchMatmulV3 {

#if QBMM_X2PG_A8W4_DIRECT_UB
// The target 5102 SDK exposes this config and the LocalTensor + L1 scale
// overload through FixpipeParamsArch3510 (FixpipeParamsC310 derives from it).
constexpr AscendC::FixpipeConfig QBMM_X2_PERGROUP_ROW_MAJOR_UB = {
    AscendC::CO2Layout::ROW_MAJOR, true};
using QbmmX2PerGroupOutputTensor = AscendC::LocalTensor<half>;
#else
using QbmmX2PerGroupOutputTensor = AscendC::GlobalTensor<half>;
#endif

// Explicit integer comparisons avoid SDK-dependent AscendC::Std min/max APIs.
__aicore__ inline uint64_t QbmmX2PerGroupMin(uint64_t lhs, uint64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline uint64_t QbmmX2PerGroupMax(uint64_t lhs, uint64_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}

// End-of-task diagnostics run on every block, including idle blocks. Unlike
// a scalar PRINTF alone, each "done" marker follows a pipeline-to-scalar wait.
template <AscendC::HardEvent Event>
__aicore__ inline void QbmmX2PerGroupDebugFinishFence(AscendC::TPipe* pipe, uint32_t stage,
                                                    uint32_t slot = 0U)
{
#if QBMM_X2PG_DEBUG
    const uint32_t block = static_cast<uint32_t>(AscendC::GetBlockIdx());
    AscendC::PRINTF("[A8W4][finish wait] block=%u stage=%u slot=%u\n", block, stage, slot);
    const AscendC::TEventID eventId = pipe->FetchEventID<Event>();
    AscendC::SetFlag<Event>(eventId);
    AscendC::WaitFlag<Event>(eventId);
    if constexpr (Event == AscendC::HardEvent::MTE1_M) {
        const AscendC::TEventID scalarEventId = pipe->FetchEventID<AscendC::HardEvent::M_S>();
        AscendC::SetFlag<AscendC::HardEvent::M_S>(scalarEventId);
        AscendC::WaitFlag<AscendC::HardEvent::M_S>(scalarEventId);
    } else if constexpr (Event == AscendC::HardEvent::MTE3_V) {
        const AscendC::TEventID scalarEventId = pipe->FetchEventID<AscendC::HardEvent::V_S>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(scalarEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(scalarEventId);
    }
    AscendC::PRINTF("[A8W4][finish done] block=%u stage=%u slot=%u\n", block, stage, slot);
#endif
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
constexpr uint64_t QBMM_X2_PERGROUP_M_SPLIT = 2UL;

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

/**
 * GM arguments shared by the AIC and AIV modules of the 1:1 mixed kernel.
 *
 * The A8W4 per-group contract is intentionally narrow:
 *   - x1: INT8, ND, transpose_x1=false;
 *   - x2: packed INT4, FRACTAL_NZ, transpose_x2=false/true;
 *   - scale: UINT64, ND, [x2Batch, ceilDiv(K, groupSizeK), N];
 *   - bias: optional FP16, converted to FP32 and added on AIV after all groups;
 *   - y: FP16, ND.
 * offset and pertokenScale remain in the public operator signature but must be
 * rejected by host checking and are therefore not carried by this structure.
 */
struct QbmmX2PerGroupA8W4Args {
    GM_ADDR x1{nullptr};
    GM_ADDR x2{nullptr};
    GM_ADDR scale{nullptr};
    GM_ADDR bias{nullptr};
    GM_ADDR y{nullptr};
    GM_ADDR workspace{nullptr};
};

/**
 * Couple the Cube producer and Vector consumer into one MC62 scalar program.
 *
 * The two stage classes retain their dtype-specific operations and buffers,
 * but cannot be dispatched as independent cores. The group scheduler drives
 * both stages; there is no ASCEND_IS_AIC/AIV or separated execution fallback.
 */
template <class AicKernel, class AivKernel>
class QbmmX2PerGroupA8W4 {
public:
    using TilingData = DequantBmm::QuantBatchMatmulV3BasicAPITilingData;

    __aicore__ inline QbmmX2PerGroupA8W4() = default;
    __aicore__ inline ~QbmmX2PerGroupA8W4() = default;

    __aicore__ inline void Init(const QbmmX2PerGroupA8W4Args& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        // g_coreType is MIX on coupled MC62: ASCEND_IS_AIC/AIV do not select
        // the two instruction pipelines. Initialize both from the same scalar.
        aicKernel_.Init(args, tilingData, pipe);
        aivKernel_.Init(args, tilingData, pipe);
#if QBMM_X2PG_DEBUG
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::PRINTF("[A8W4][backend] directUB=%u\n",
                            static_cast<uint32_t>(QBMM_X2PG_A8W4_DIRECT_UB));
            AscendC::PRINTF("[A8W4][MIX init] M=%u N=%u K=%u G=%u baseM=%u baseN=%u\n",
                            static_cast<uint32_t>(tilingData->matmulTiling.m),
                            static_cast<uint32_t>(tilingData->matmulTiling.n),
                            static_cast<uint32_t>(tilingData->matmulTiling.k),
                            static_cast<uint32_t>(tilingData->params.groupSizeK),
                            static_cast<uint32_t>(tilingData->matmulTiling.baseM),
                            static_cast<uint32_t>(tilingData->matmulTiling.baseN));
        }
#endif
    }

    __aicore__ inline void Process()
    {
        // Interleave group production and consumption. Running all AIC work
        // first would exhaust the two credits before Vector could return them.
        aicKernel_.Process(aivKernel_);
    }

private:
    AicKernel aicKernel_;
    AivKernel aivKernel_;
};

} // namespace QuantBatchMatmulV3
