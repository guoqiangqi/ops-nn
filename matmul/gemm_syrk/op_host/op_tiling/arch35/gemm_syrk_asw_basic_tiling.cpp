/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_asw_basic_tiling.cpp
 * \brief GemmSyrk ASW basic tiling template. Reuses the batch matmul ASW basic
 * tiling computation (baseM/baseN/baseK rebalance, L1 tiling, tail handling)
 * and appends the alpha/beta scalars to the GemmSyrk tiling data.
 */
#include "gemm_syrk_asw_basic_tiling.h"

#include <algorithm>
#include <memory>
#include <new>

#include "gemm_syrk_tiling_strategy.h"
#include "matmul/gemm_syrk/op_kernel/arch35/gemm_syrk_tiling_key.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace {
constexpr size_t ATTR_ALPHA_IDX = 0;
constexpr size_t ATTR_BETA_IDX = 1;
} // namespace

namespace optiling {
namespace gemm_syrk {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(GemmSyrk, GemmSyrkAswBasicTiling, DAV_3510, SYRK_ASW_BASIC_INHERITED_FROM_BMMV3);

bool GemmSyrkAswBasicTiling::IsCapable()
{
    // All GemmSyrk validation runs in the facade; the base class re-checks the
    // batch/type constraints with bType/batch mirrored from a, which hold.
    return BatchMatMulV3AswBasicTiling::IsCapable();
}

uint64_t GemmSyrkAswBasicTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(SYRK_KERNEL_BASIC);
}

ge::graphStatus GemmSyrkAswBasicTiling::GetTilingDataProcess(GemmSyrkTilingData& tilingData) const
{
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::GetTilingDataProcess(tilingData.matMulTilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // BlockMmadSyrk pair-mode contract (see block_mmad_syrk.h):
    //   1. baseM * baseN * sizeof(float) <= l0CSize / 4: the UB epilogue area
    //      hosts TWO fp32 accumulator images of the single L0C slot -- the
    //      (i, j) ND image for AIV sub-block 0 and the (j, i) DN-transposed
    //      image for sub-block 1 (both fixpiped from one L0C half-slot) -- so
    //      one accumulator footprint must fit a quarter of L0C to leave UB
    //      room for both AIVs' staging.
    //   2. mL1 <= min(baseM, baseN) and nL1 <= min(baseM, baseN): tile (j, i)
    //      swaps the M/N extents of the pair, so each of mL1/nL1 must satisfy
    //      BOTH the epilogue's single-N-chunk rule (nL1Iter == 1, no handshake
    //      mismatch) and its baseM row clamp (no row truncation).
    //   3. mTailCnt == nTailCnt == 1: no per-core tail splitting of a pair tile.
    //   4. baseN stays 16-aligned after the L0C-fit clamp so the padded NZ
    //      images match the L1 slot size estimates.
    auto& matmulTiling = tilingData.matMulTilingData.matMulTilingData;
    constexpr uint64_t syrkBlockAlign = 16UL;
    const uint64_t l0cQuarterElems = compileInfo_.l0CSize / 4UL / sizeof(float);
    if (static_cast<uint64_t>(matmulTiling.baseM) > l0cQuarterElems / syrkBlockAlign) {
        uint64_t baseMNew = l0cQuarterElems / syrkBlockAlign;
        baseMNew -= baseMNew % syrkBlockAlign;
        matmulTiling.baseM = static_cast<uint32_t>(std::max(baseMNew, syrkBlockAlign));
    }
    if (static_cast<uint64_t>(matmulTiling.baseM) * static_cast<uint64_t>(matmulTiling.baseN) > l0cQuarterElems) {
        uint64_t baseNNew = l0cQuarterElems / matmulTiling.baseM;
        baseNNew -= baseNNew % syrkBlockAlign;
        matmulTiling.baseN = static_cast<uint32_t>(std::max(baseNNew, syrkBlockAlign));
        matmulTiling.l0cDB = 2;
    }
    const uint64_t baseCap =
        std::min(static_cast<uint64_t>(matmulTiling.baseM), static_cast<uint64_t>(matmulTiling.baseN));
    matmulTiling.mL1 = static_cast<uint32_t>(std::min(static_cast<uint64_t>(matmulTiling.mL1), baseCap));
    matmulTiling.nL1 = static_cast<uint32_t>(std::min(static_cast<uint64_t>(matmulTiling.nL1), baseCap));
    matmulTiling.mTailCnt = 1;
    matmulTiling.nTailCnt = 1;

    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const auto* alpha = attrs->GetAttrPointer<float>(ATTR_ALPHA_IDX);
    const auto* beta = attrs->GetAttrPointer<float>(ATTR_BETA_IDX);
    tilingData.alpha = alpha == nullptr ? 1.0F : *alpha;
    tilingData.beta = beta == nullptr ? 1.0F : *beta;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSyrkAswBasicTiling::GetTilingData(TilingResult& tiling) const
{
    std::shared_ptr<GemmSyrkTilingData> tilingData;
    try {
        tilingData = std::make_shared<GemmSyrkTilingData>();
    } catch (const std::bad_alloc&) {
        OP_LOGE(context_->GetNodeName(), "Failed to allocate memory for tilingData");
        return ge::GRAPH_FAILED;
    }
    const ge::graphStatus ret = GetTilingDataProcess(*tilingData);
    tiling.tilingData = tilingData;
    tiling.tilingDataSize = sizeof(GemmSyrkTilingData);
    return ret;
}

} // namespace gemm_syrk
} // namespace optiling
