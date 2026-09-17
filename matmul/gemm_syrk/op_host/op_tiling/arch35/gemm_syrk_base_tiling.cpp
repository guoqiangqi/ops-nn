/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_base_tiling.cpp
 * \brief GemmSyrk base tiling template: the BatchMatMulV3 ASW basic tiling
 * computation followed by the syrk-specific symmetric square clamps, both in
 * DoOpTiling.
 */

#include "gemm_syrk_base_tiling.h"

#include <algorithm>

#include "gemm_syrk_tiling_key.h"
#include "gemm_syrk_tiling_strategy.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"

namespace {
constexpr size_t ATTR_TRANSPOSE_X_IDX = 2;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
} // namespace

namespace optiling {
namespace gemm_syrk {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(GemmSyrk, GemmSyrkBaseTiling, DAV_3510, SYRK_BASE);

bool GemmSyrkBaseTiling::IsCapable()
{
    // The Blaze FmmWithScaleAdd syrk assembly is MIX (1 AIC : 2 AIV).
    if (compileInfo_.aicNum == 0UL || compileInfo_.aivNum != compileInfo_.aicNum * NUM_TWO) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "GemmSyrk requires aicNum:aivNum = 1:2 (MIX), aicNum=%lu, aivNum=%lu",
                              compileInfo_.aicNum, compileInfo_.aivNum);
        return false;
    }
    // The base class re-checks the batch/type constraints with bType/batch
    // mirrored from a, which hold.
    return BatchMatMulV3AswBasicTiling::IsCapable();
}

ge::graphStatus GemmSyrkBaseTiling::DoOpTiling()
{
    // Step 1: the BatchMatMulV3 ASW basic tiling strategy -- baseM/baseN/baseK
    // rebalance over the core grid, L1 tiling (stepM/stepN/stepKa/stepKb,
    // l1BufferNum), tail handling and usedCoreNum.
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::DoOpTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Step 2: BlockMmadSyrk symmetric square contract (see
    // block_mmad_syrk.h), clamped onto the ASW runInfo so the base
    // GetTilingDataProcess emits it directly:
    //   1. baseM == baseN == mL1 == nL1 (mL1 >= baseM with equality): the
    //      (j, i) mirror tile swaps the M/N extents of the pair, so one
    //      symmetric block size satisfies the epilogue's single-N-chunk rule
    //      (nL1Iter == 1, no handshake mismatch) and its baseM/baseN row
    //      clamps for both tiles, and keeps the L1 slot sizing symmetric for
    //      the transposed (transpose_x) storage.
    //   2. baseM * baseN * sizeof(float) <= l0cSize / 2: the single L0C
    //      accumulator lives in one L0C half-slot (BufferManager<4,4,2> slots,
    //      same per-slot budget as the fmm matmul block). The two fp32 UB
    //      images (ND for AIV sub-block 0, DN-transposed for sub-block 1) are
    //      per-sub-block: each fixpipe targets its own sub via
    //      l0c_to_ub_params.sub_block_id, so one AIV's UB only hosts ONE
    //      image -- the binding UB budget is image + epilogue staging + 2KB
    //      scratch <= TOTAL_UB_SIZE (248KB on DAV_3510), which a 176x176 fp32
    //      image (121KB) + 126KB staging satisfies. With baseM == baseN this
    //      bounds the symmetric block by floor16(sqrt(l0cSize / 2 / sizeof(float))).
    //   3. mTailCnt == nTailCnt == 1: no per-core tail splitting of a pair tile.
    //   4. The block stays 16-aligned so the padded NZ images match the L1
    //      slot size estimates (A+B per L1 stage: 2 * baseBlock * kL1 * 2B
    //      must fit an L1 half). No L0C double buffering is needed: each
    //      slot's single L0C accumulator is fixpiped out twice (nz2nd +
    //      nz2dn) to the two AIV sub-blocks.
    constexpr uint64_t syrkBlockAlign = 16UL;
    const uint64_t mAlign = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    const uint64_t nAlign = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    const uint64_t l0cHalfSlotElems = compileInfo_.l0CSize / 2UL / sizeof(float);
    uint64_t l0cBlockCap = syrkBlockAlign;
    while ((l0cBlockCap + syrkBlockAlign) * (l0cBlockCap + syrkBlockAlign) <= l0cHalfSlotElems) {
        l0cBlockCap += syrkBlockAlign;
    }
    // The ASW baseM/baseN reflect the generic matmul's asymmetric trans
    // heuristics (e.g. baseM=256 / baseN=128 for the both-trans case, chosen
    // for L0-cache locality of the dense B operand) and are NOT syrk
    // constraints: the symmetric square contract reshapes the layout anyway
    // (stepM == stepN == 1, single nd2nz dual-view fetch). Bound the block by
    // the real budgets instead:
    //   - L0C half-slot accumulator: l0cBlockCap (above);
    //   - L0A/L0B slot: one L0 step loads baseBlock x baseK A-tile and
    //     baseK x baseBlock B-tile, each must fit one half of the 64KB L0A
    //     (resp. L0B): baseBlock * baseK <= l0aSize / 2 / dtypeSize. The ASW
    //     baseK varies per shape (64/128/256); without this clamp a relaxed
    //     baseBlock overflows the L0 slot and faults the aicore.
    //   - L1 stage budget: SYRK_L1_STAGES == 2, one stage hosts the A+B pair
    //     images (2 * baseBlock * kL1 * dtype) within an L1 half.
    constexpr uint64_t syrkDtypeBytes = 2UL; // A is fp16/bf16
    const uint64_t kL1ForBudget = std::max<uint64_t>(runInfo_.baseK * runInfo_.stepKa, syrkBlockAlign);
    uint64_t l1BlockCap = compileInfo_.l1Size / 2UL / (2UL * syrkDtypeBytes * kL1ForBudget);
    l1BlockCap = (l1BlockCap / syrkBlockAlign) * syrkBlockAlign;
    uint64_t l0BlockCap = compileInfo_.l0ASize / 2UL / syrkDtypeBytes / runInfo_.baseK;
    l0BlockCap = (l0BlockCap / syrkBlockAlign) * syrkBlockAlign;
    //   - Wave-aware bound: the upper-triangle slot count is nB*(nB+1)/2 with
    //     nB = ceil(m/block). Enlarging the block past the one-wave point only
    //     idles AICs (bigger per-slot cube, fewer busy cores), while shrinking
    //     below it tips into a second wave. Take the largest nB whose slot
    //     count still fits usedCoreNum and the smallest 16-aligned block for
    //     that nB: most busy cores at the minimum one-wave slot cube.
    uint64_t waveN = 1;
    while ((waveN + 1) * (waveN + 2) / 2 <= runInfo_.usedCoreNum) {
        ++waveN;
    }
    uint64_t waveBlockCap = ops::CeilAlign(ops::CeilDiv(mAlign, waveN), syrkBlockAlign);
    OP_LOGI("GemmSyrk",
            "syrk clamp inputs: baseM=%lu baseN=%lu stepM=%lu stepN=%lu baseK=%lu kL1=%lu l0cBlockCap=%lu "
            "l1BlockCap=%lu l0BlockCap=%lu waveBlockCap=%lu",
            runInfo_.baseM, runInfo_.baseN, runInfo_.stepM, runInfo_.stepN, runInfo_.baseK, kL1ForBudget, l0cBlockCap,
            l1BlockCap, l0BlockCap, waveBlockCap);
    uint64_t syrkBase = std::min({mAlign, nAlign, l0cBlockCap, l1BlockCap, l0BlockCap, waveBlockCap});
    syrkBase -= syrkBase % syrkBlockAlign;
    syrkBase = std::max(syrkBase, syrkBlockAlign);
    runInfo_.baseM = syrkBase;
    runInfo_.baseN = syrkBase;
    // Single L1 step so the derived mL1/nL1 (baseM * stepM, baseN * stepN)
    // equal the symmetric block.
    runInfo_.stepM = 1UL;
    runInfo_.stepN = 1UL;
    // No per-core tail splitting of a pair tile.
    runInfo_.tailInfo.mCnt = 1UL;
    runInfo_.tailInfo.nCnt = 1UL;
    return ge::GRAPH_SUCCESS;
}

uint64_t GemmSyrkBaseTiling::GetTilingKey() const
{
    // Consumed only for the TilingResult and DumpTilingInfo; the
    // GemmSyrkTiling facade computes the authoritative key in its DoTiling.
    const auto* attrs = context_->GetAttrs();
    const auto* transposeX = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_X_IDX);
    return GemmSyrkTilingKey().SetTrans(transposeX != nullptr && *transposeX).GetTilingKey();
}

} // namespace gemm_syrk
} // namespace optiling
