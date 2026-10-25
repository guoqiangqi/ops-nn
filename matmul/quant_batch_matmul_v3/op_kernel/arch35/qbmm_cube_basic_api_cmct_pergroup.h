/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file qbmm_cube_basic_api_cmct_pergroup.h
 * \brief 1952 per-channel Basic API composition adapted for X2 per-group.
 */
#pragma once
#include "quant_batch_matmul_v3_tiling_data.h"
#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/block/block_mmad_a8w8_fixpipe_quant_pergroup.h"
#include "cmct/epilogue/block_epilogue_x2_pergroup.h"
#include "cmct/kernel/kernel_qbmm_cube_pergroup.h"

namespace QuantBatchMatmulV3 {

template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class C_TYPE,
          class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmX2PerGroupBasicApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR cGM, GM_ADDR workspace,
    const void* tilingData, AscendC::TPipe* pipe)
{
    using L1TileShape = AscendC::Shape<Cmct::Gemm::_0, Cmct::Gemm::_0, Cmct::Gemm::_0>;
    using L0TileShape = AscendC::Shape<Cmct::Gemm::_0, Cmct::Gemm::_0, Cmct::Gemm::_0>;
    using ProblemShape = Cmct::Gemm::MatmulShape;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = Cmct::Gemm::MatmulWithScale<
        AscendC::Shape<Cmct::Gemm::_0, Cmct::Gemm::_0, Cmct::Gemm::_0, Cmct::Gemm::_0>, FULL_LOAD_MODE>;
    using BlockMmad = Cmct::Gemm::Block::BlockMmadA8W8FixpipeQuantPerGroup<
        DispatchPolicy, L1TileShape, L0TileShape, A_TYPE, aLayout, B_TYPE, bLayout,
        C_TYPE, cLayout, SCALE_TYPE>;
    // X2 per-group applies FP16 bias exclusively in the AIV output domain.
    using BlockEpilogue = Cmct::Gemm::Block::BlockEpilogueX2PerGroup<C_TYPE, cLayout, half>;
    using MatmulKernel = Cmct::Gemm::Kernel::QuantMmBatchCubePerGroup<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using QBMMTiling = typename MatmulKernel::QBMMTiling;

    const auto* quantBmmTilingData =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const auto& mm = quantBmmTilingData->matmulTiling;
    const auto& data = quantBmmTilingData->params;
    const auto& sliding = quantBmmTilingData->adaptiveSlidingWin;
    QBMMTiling qbmmParams{
        data.batchA1, data.batchA2, data.batchA3, data.batchA4,
        data.batchB1, data.batchB2, data.batchB3, data.batchB4,
        data.batchC1, data.batchC2, data.batchC3, data.batchC4,
        data.biasThreeDim, mm.kAL1, mm.kBL1, mm.scaleKL1, mm.nBufferNum,
        mm.baseM, mm.baseN, mm.baseK, static_cast<uint32_t>(mm.dbL0C),
        static_cast<uint32_t>(data.groupSizeK)};
    Params params{
        {static_cast<int64_t>(mm.m), static_cast<int64_t>(mm.n),
         static_cast<int64_t>(mm.k), static_cast<int64_t>(data.batchC)},
        {aGM, bGM, cGM, nullptr, scale},
        {cGM, bias},
        {mm.baseM, mm.baseN, sliding.mTailTile, sliding.nTailTile,
         sliding.mBaseTailSplitCnt, sliding.nBaseTailSplitCnt,
         sliding.mTailMain, sliding.nTailMain},
        qbmmParams, workspace};
    MatmulKernel qbmm;
    qbmm(params, pipe);
}

} // namespace QuantBatchMatmulV3
