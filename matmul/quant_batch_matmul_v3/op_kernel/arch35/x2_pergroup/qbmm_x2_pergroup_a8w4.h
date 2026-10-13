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

namespace QuantBatchMatmulV3 {

// Explicit integer comparisons avoid SDK-dependent AscendC::Std min/max APIs.
__aicore__ inline uint64_t QbmmX2PerGroupMin(uint64_t lhs, uint64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline uint64_t QbmmX2PerGroupMax(uint64_t lhs, uint64_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}

// 1952 AIC:AIV mode-4 ring protocol. Slots 8/9 carry AIV->AIC
// credits, while slots 10/11 carry AIC->AIV data-ready messages.
// Keep these IDs disjoint from the framework-reserved 0..5 range.
constexpr uint16_t QBMM_X2_PERGROUP_VEC2CUBE_FLAG = 8U;
constexpr uint16_t QBMM_X2_PERGROUP_CUBE2VEC_FLAG = 10U;
constexpr uint8_t QBMM_X2_PERGROUP_RING_DEPTH = 2U;
constexpr uint8_t QBMM_X2_PERGROUP_SYNC_MODE = 4U;
constexpr uint64_t QBMM_X2_PERGROUP_M_SPLIT = 2UL;

/**
 * GM arguments shared by the AIC and AIV halves of the 1:1 mixed kernel.
 *
 * The A8W4 per-group contract is intentionally narrow:
 *   - x1: INT8, ND, transpose_x1=false;
 *   - x2: packed INT4, FRACTAL_NZ, transpose_x2=false/true;
 *   - scale: UINT64, ND, [x2Batch, ceilDiv(K, groupSizeK), N];
 *   - bias: optional INT32;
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
 * Compose the independently implemented AIC and AIV halves.
 *
 * AicKernel and AivKernel use the same Init contract. Keeping orchestration in
 * this header makes the device entry independent from their internal buffer
 * layouts and keeps the A8W4 dispatch isolated from the A8W8 implementation.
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
        AscendC::PRINTF("[TTTTTTTTTTTTTT]%d\n", g_coreType);
        if ASCEND_IS_AIC {
            AscendC::PRINTF("AIC");
            aicKernel_.Init(args, tilingData, pipe);
        }
        if ASCEND_IS_AIV {
            aivKernel_.Init(args, tilingData, pipe);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            aicKernel_.Process();
        }
        if ASCEND_IS_AIV {
            aivKernel_.Process();
        }
    }

private:
    AicKernel aicKernel_;
    AivKernel aivKernel_;
};

} // namespace QuantBatchMatmulV3
