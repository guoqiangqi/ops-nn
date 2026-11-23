/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */
#pragma once
#include "../dual_level_quant_batch_matmul_tiling_data.h"
#include "../dual_level_quant_batch_matmul_blaze_config.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/epilogue/block/block_epilogue_dual_level_scale.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx_dual_level.h"

namespace DualLevelQuantBatchMatmul::Arch35 {
template <class AType, class BType, class OutType, class LayoutA, class LayoutB, class LayoutC>
struct DualLevelQuantBatchMatmulBlaze {
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<
        0, false, Blaze::Gemm::KernelGroupedMmadWithDualLevelScaleMx>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, AType, LayoutA, BType, LayoutB, OutType, LayoutC, float, LayoutC>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueDualLevelScale<OutType>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, 0, LayoutA, LayoutB, AType>;
    using Kernel = Blaze::Gemm::Kernel::DualLevelQuantBatchMatmulKernel<ProblemShape, Mmad, Epilogue, Scheduler>;
    using Params = typename Kernel::Params;
    static_assert(BlazeConfig::LEVEL0_K == Kernel::LEVEL0_K);
    static_assert(BlazeConfig::SCALE_WINDOW_K == Kernel::SCALE_WINDOW_K);
    static_assert(BlazeConfig::MICRO_M == Mmad::DUAL_LEVEL_L0_BASE_M);
    static_assert(BlazeConfig::MICRO_N == Mmad::DUAL_LEVEL_L0_BASE_N);
    static_assert(BlazeConfig::PARTIAL_BUFFERS == Kernel::PARTIAL_BUFFERS);

    static __aicore__ inline Params MakeParams(const DualLevelQuantBatchMatmulBasicTilingData& tiling,
        GM_ADDR x1, GM_ADDR x2, GM_ADDR scaleA0, GM_ADDR scaleA1, GM_ADDR scaleB0, GM_ADDR scaleB1,
        GM_ADDR bias, GM_ADDR y)
    {
        Params params{};
        params.problemShape = ProblemShape{tiling.mSize, tiling.nSize, tiling.kSize, 1L};
        params.mmadParams.aGmAddr = x1;
        params.mmadParams.bGmAddr = x2;
        params.mmadParams.scaleAGmAddr = scaleA1;
        params.mmadParams.scaleBGmAddr = scaleB1;
        // The shared MMAD address structure also carries output/bias, but the producer never consumes them.
        params.mmadParams.cGmAddr = y;
        params.mmadParams.biasGmAddr = tiling.hasBias ? bias : nullptr;
        params.schParams = {BlazeConfig::BASE_M, BlazeConfig::BASE_N, 1L, 1L, 1L, 1L,
                            BlazeConfig::BASE_M, BlazeConfig::BASE_N};
        params.epilogueParams = {scaleA0, scaleB0, tiling.hasBias ? bias : nullptr, y};
        return params;
    }
};

template <class AType, class BType, class OutType, class LayoutA, class LayoutB, class LayoutC>
__aicore__ inline void DualLevelQuantBatchMatmulBlazeKernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR scaleA0,
    GM_ADDR scaleA1, GM_ADDR scaleB0, GM_ADDR scaleB1, GM_ADDR bias, GM_ADDR y, const void* tilingData)
{
    using Adapter = DualLevelQuantBatchMatmulBlaze<AType, BType, OutType, LayoutA, LayoutB, LayoutC>;
    const auto& tiling = *static_cast<const DualLevelQuantBatchMatmulBasicTilingData*>(tilingData);
    typename Adapter::Kernel kernel;
    kernel(Adapter::MakeParams(tiling, x1, x2, scaleA0, scaleA1, scaleB0, scaleB1, bias, y));
}
} // namespace DualLevelQuantBatchMatmul::Arch35
