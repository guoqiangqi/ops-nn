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
 * \file quant_batch_matmul_v3_pergroup.h
 * \brief Operator tiling adapter and CMCT composition for MC62 X2 per-group.
 */
#pragma once
#include "quant_batch_matmul_v3_tiling_data.h"
#include "cmct/block/block_mmad_qbmm_pergroup.h"
#include "cmct/epilogue/block_epilogue_qbmm_pergroup.h"
#include "cmct/kernel/kernel_qbmm_pergroup.h"

namespace QuantBatchMatmulV3 {

// Select cache reuse from actual device resources and a complete-K resident window.
__aicore__ inline bool CanX2PerGroupBroadcastReuse(
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data, uint64_t residentBytes)
{
    const auto& mm = data.matmulTiling;
    const auto& p = data.params;
    const uint64_t cores = AscendC::GetBlockNum();
    if (mm.m == 0U || mm.n == 0U || mm.k == 0U || mm.baseM == 0U || mm.baseN == 0U ||
        p.groupSizeK == 0UL || p.batchC <= 1UL || cores == 0UL || residentBytes > AscendC::TOTAL_L1_SIZE) {
        return false;
    }
    const uint64_t batchA = p.batchA1 * p.batchA2 * p.batchA3 * p.batchA4;
    const uint64_t batchB = p.batchB1 * p.batchB2 * p.batchB3 * p.batchB4;
    if (batchA >= p.batchC && batchB >= p.batchC) {
        return false;
    }
    const uint64_t mCount = (static_cast<uint64_t>(mm.m) + mm.baseM - 1UL) / mm.baseM;
    const uint64_t nCount = (static_cast<uint64_t>(mm.n) + mm.baseN - 1UL) / mm.baseN;
    const uint64_t tiles = mCount * nCount;
    const uint64_t groups = Cmct::Gemm::Min<uint64_t>(p.batchC, (cores + tiles - 1UL) / tiles);
    return (p.batchC + groups - 1UL) / groups > 1UL;
}

// This bridge is the only operator-ABI conversion. Each CMCT component receives
// its own Params, following BlockMmadMx / QuantMmBatchPertile composition.
template <class Kernel>
__aicore__ inline typename Kernel::Params MakeX2PerGroupCmctTiling(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y,
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data)
{
    using BlockMmad = typename Kernel::BlockMmadOp;
    using WeightTraits = typename BlockMmad::WeightTraits;
    using BType = typename BlockMmad::BType;
    typename Kernel::Params result{};
    const auto& mm = data.matmulTiling;
    const auto& p = data.params;
    const uint64_t groupCount = Cmct::Gemm::CeilDiv(static_cast<uint64_t>(mm.k), p.groupSizeK);
    const bool pairReduction = Kernel::UsePairReduction(mm.k, p.groupSizeK, mm.dbL0C);
    constexpr auto loadMode = BlockMmad::LOAD_MODE;

    result.problemShape = {static_cast<int64_t>(mm.m), static_cast<int64_t>(mm.n),
                           static_cast<int64_t>(mm.k), static_cast<int64_t>(p.batchC)};
    auto& compute = result.mmadParams;
    compute.aGmAddr = x1;
    compute.bGmAddr = x2;
    compute.scaleGmAddr = scale;
    compute.m = mm.m;
    compute.n = mm.n;
    compute.k = mm.k;
    compute.baseM = mm.baseM;
    compute.baseN = mm.baseN;
    compute.baseK = mm.baseK;
    compute.dbL0C = mm.dbL0C;
    compute.broadcastReuse = false;
    compute.l1Params = {mm.kAL1, mm.kBL1, p.groupSizeK};
    const Cmct::Gemm::Block::X2PerGroupL1LayoutParams layoutParams{
        mm.m, mm.k, mm.baseM, mm.baseN, mm.kAL1, mm.kBL1, groupCount,
        static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>()),
        static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>()),
        WeightTraits::ELEMENTS_PER_BYTE, BlockMmad::transB, loadMode};
    compute.l1Layout = Cmct::Gemm::Block::X2PerGroupL1Layout::Calculate(layoutParams);
    if constexpr (loadMode != Cmct::Gemm::X2PerGroupLoadMode::B_FULL_LOAD) {
        auto residentParams = layoutParams;
        residentParams.loadMode = Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD;
        const auto resident = Cmct::Gemm::Block::X2PerGroupL1Layout::Calculate(residentParams);
        compute.broadcastReuse = CanX2PerGroupBroadcastReuse(data, resident.bufferStride);
        if (compute.broadcastReuse) {
            // A normal key may have partial Host K windows; cache reuse owns a full-K window.
            compute.l1Layout = resident;
        }
    }

    result.epilogueParams = {y, bias, mm.m, mm.n, mm.baseM, mm.baseN, pairReduction};
    result.groupParams = {p.groupSizeK, mm.dbL0C, pairReduction};
    auto& schedule = result.schParams;
    schedule.baseM = mm.baseM;
    schedule.baseN = mm.baseN;
    schedule.batch = {p.batchA1, p.batchA2, p.batchA3, p.batchA4,
                      p.batchB1, p.batchB2, p.batchB3, p.batchB4,
                      p.batchC1, p.batchC2, p.batchC3, p.batchC4};
    schedule.aFullLoad = loadMode == Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD;
    schedule.bFullLoad = loadMode == Cmct::Gemm::X2PerGroupLoadMode::B_FULL_LOAD;
    schedule.broadcastReuse = compute.broadcastReuse;
    schedule.aPanelBytes = compute.l1Layout.aElements * sizeof(int8_t);
    schedule.bPanelBytes =
        Cmct::Gemm::CeilDiv(compute.l1Layout.bElements, WeightTraits::ELEMENTS_PER_BYTE) +
        groupCount * compute.l1Layout.alignedN * sizeof(uint64_t);
    // Host leaves unused scaleKL1/nBufferNum/weightMustHitL2 at zero. This
    // route uses the explicit layout above and preserves its existing L2 policy.
    return result;
}

// The dispatch selects INT8 or INT4 weights; both use this CMCT composition.
template <class BType, bool TransB, Cmct::Gemm::X2PerGroupLoadMode LoadMode>
__aicore__ inline void QbmmX2PerGroupCmctKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y,
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data, AscendC::TPipe* pipe)
{
    using BlockMmad = Cmct::Gemm::Block::BlockMmadX2PerGroup<
        Cmct::Gemm::X2PerGroupWeightTraits<BType>, TransB, LoadMode>;
    using BlockEpilogue = Cmct::Gemm::Block::BlockEpilogueX2PerGroup;
    // X2 adapts the existing PerChannel traversal to fixed tiles on this coupled
    // route, while retaining its own batch, resident and broadcast assignment.
    using BlockScheduler = Cmct::Gemm::X2PerGroupFixedTileWindowScheduler;
    using Kernel = Cmct::Gemm::Kernel::QuantMmBatchX2PerGroup<
        Cmct::Gemm::MatmulShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    const auto params = MakeX2PerGroupCmctTiling<Kernel>(x1, x2, scale, bias, y, data);
    Kernel kernel;
    kernel(params, pipe);
}

} // namespace QuantBatchMatmulV3
