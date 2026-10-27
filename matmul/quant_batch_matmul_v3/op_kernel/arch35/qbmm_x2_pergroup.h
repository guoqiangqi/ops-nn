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
 * \file qbmm_x2_pergroup.h
 * \brief Operator tiling adapter and CMCT composition for MC62 X2 per-group.
 */
#pragma once
#include "quant_batch_matmul_v3_tiling_data.h"
#include "cmct/block/block_mmad_x2_pergroup.h"
#include "cmct/epilogue/block_epilogue_x2_pergroup.h"
#include "cmct/kernel/kernel_qbmm_x2_pergroup.h"

namespace QuantBatchMatmulV3 {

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
    const uint64_t groupCount = (static_cast<uint64_t>(mm.k) + p.groupSizeK - 1UL) / p.groupSizeK;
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
    compute.l1Params = {mm.kAL1, mm.kBL1, p.groupSizeK};
    const Cmct::Gemm::Block::X2PerGroupL1LayoutParams layoutParams{
        mm.m, mm.k, mm.baseM, mm.baseN, mm.kAL1, mm.kBL1, groupCount,
        static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>()),
        static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>()),
        WeightTraits::ELEMENTS_PER_BYTE, BlockMmad::transB, loadMode};
    compute.l1Layout = Cmct::Gemm::Block::X2PerGroupL1Layout::Calculate(layoutParams);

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
    schedule.fullKLoad = loadMode != Cmct::Gemm::X2PerGroupLoadMode::STREAMING;
    schedule.broadcastReuse = loadMode == Cmct::Gemm::X2PerGroupLoadMode::BROADCAST_REUSE;
    schedule.aPanelBytes = compute.l1Layout.aElements * sizeof(int8_t);
    schedule.bPanelBytes =
        (compute.l1Layout.bElements + WeightTraits::ELEMENTS_PER_BYTE - 1UL) / WeightTraits::ELEMENTS_PER_BYTE +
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
    // Share PerChannel's M-window coordinates with fixed tiles on this coupled
    // route. Its task-ratio division and tail-resplit contract do not apply here.
    using BlockScheduler = Cmct::Gemm::X2PerGroupFixedTileWindowScheduler;
    using Kernel = Cmct::Gemm::Kernel::QuantMmBatchX2PerGroup<
        Cmct::Gemm::MatmulShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    const auto params = MakeX2PerGroupCmctTiling<Kernel>(x1, x2, scale, bias, y, data);
    Kernel kernel;
    kernel(params, pipe);
}


// Host/kernel wire conversion stays in the operator adapter. The CMCT components
// receive their typed Params and retain compile-time loading policies.
template <class BType, bool TransB>
__aicore__ inline void QbmmX2PerGroupCmctKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y,
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data, AscendC::TPipe* pipe)
{
    using Mode = Cmct::Gemm::X2PerGroupLoadMode;
    if (data.adaptiveSlidingWin.reserved > static_cast<uint32_t>(Mode::BROADCAST_REUSE)) {
        return;
    }
    switch (static_cast<Mode>(data.adaptiveSlidingWin.reserved)) {
        case Mode::STREAMING:
            QbmmX2PerGroupCmctKernel<BType, TransB, Mode::STREAMING>(x1, x2, scale, bias, y, data, pipe);
            return;
        case Mode::FULL_K:
            QbmmX2PerGroupCmctKernel<BType, TransB, Mode::FULL_K>(x1, x2, scale, bias, y, data, pipe);
            return;
        case Mode::A_FULL_LOAD:
            QbmmX2PerGroupCmctKernel<BType, TransB, Mode::A_FULL_LOAD>(x1, x2, scale, bias, y, data, pipe);
            return;
        case Mode::B_FULL_LOAD:
            QbmmX2PerGroupCmctKernel<BType, TransB, Mode::B_FULL_LOAD>(x1, x2, scale, bias, y, data, pipe);
            return;
        case Mode::BROADCAST_REUSE:
            QbmmX2PerGroupCmctKernel<BType, TransB, Mode::BROADCAST_REUSE>(x1, x2, scale, bias, y, data, pipe);
            return;
        default:
            return; // Invalid private metadata must not select an unknown L1 layout.
    }
}

} // namespace QuantBatchMatmulV3
