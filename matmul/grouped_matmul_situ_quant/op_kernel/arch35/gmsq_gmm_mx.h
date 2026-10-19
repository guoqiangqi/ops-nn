/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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
 * \file gmsq_gmm_mx.h
 * \brief MXFP8(E4M3) x MXFP4(E2M1) grouped-matmul + SiTU MX epilogue.
 *
 * This is deliberately a thin adapter over the ops-tensor tile-fused A8W4
 * component. scaleA/scaleB are E8M0 block scales; y/yScale are produced
 * directly without a BF16 global-memory hand-off.
 */
#pragma once

#include "kernel_operator.h"
#include "tensor_api/tensor.h"
#include "blaze/epilogue/block/block_epilogue_situ_mx_quant.h"
#include "blaze/gemm/kernel/kernel_wqgmm_situ_mx.h"
#include "grouped_matmul_situ_quant_tiling_data.h"

#if !defined(BLAZE_GMSQ_UB_HANDOFF_VERSION) || BLAZE_GMSQ_UB_HANDOFF_VERSION < 5
#error "GroupedMatmulSituQuant requires ops-tensor v5 compact-tile support. Update the sibling ops-tensor source before building."
#endif

namespace GMSQ {

template <bool HasLinearBeta>
__aicore__ inline void InvokeGmmSituQuantMx(GM_ADDR x, GM_ADDR weight, GM_ADDR scaleB, GM_ADDR scaleA,
                                             GM_ADDR groupList, GM_ADDR y, GM_ADDR yScale,
                                             const GroupedMatmulSituQuantTilingData* tilingData)
{
    using AType = fp8_e4m3fn_t;
    using BType = fp4x2_e2m1_t;
    using ScaleType = fp8_e8m0_t;
    using CType = bfloat16_t;
    using BiasType = bfloat16_t;
    using DispatchPolicy = Blaze::Gemm::GroupedMatmulWithWeightQuantMx;
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::zn_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using LayoutScaleA = asc::te::scalea_nd_layout_ptn;
    using LayoutScaleB = asc::te::scaleb_dn_layout_ptn;
    using ProblemShape = decltype(asc::te::make_shape(0UL, 0UL, 0UL, 0UL));
    using BlockScheduler = Blaze::Gemm::Kernel::BlockSchedulerWqgmmNResplit<
        decltype(asc::te::make_shape(0UL, 0UL, 0UL))>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AscendC::Std::tuple<AType, ScaleType>, AscendC::Std::tuple<LayoutA, LayoutScaleA>,
        AscendC::Std::tuple<BType, ScaleType>, AscendC::Std::tuple<LayoutB, LayoutScaleB>, CType, LayoutC,
        BiasType, LayoutBias>;
    // Fusion-only two-slot output UB policy. Standalone users keep the
    // component's default four-slot allocation and scheduling unchanged.
    using BlockPrologue = Blaze::Gemm::Kernel::GroupedWeightPrologueMx<AType, BType, BiasType, true>;
    using BlockEpilogue =
        Blaze::Epilogue::Block::BlockEpilogueSituMxQuant<fp8_e4m3fn_t, HasLinearBeta>;
    // false means all expert weights are stored in one continuous tensor.
    using KernelImpl = Blaze::Gemm::Kernel::GmmWeightQuantSituMxKernel<
        ProblemShape, BlockMmad, BlockScheduler, BlockEpilogue, BlockPrologue, false>;

    const auto& mx = tilingData->mxGmm;
    typename BlockMmad::Params mmParams{x, scaleA, scaleB, nullptr, nullptr};
    typename BlockScheduler::Params schedulerParams{
        mx.mainBlockCount, mx.mainBlockSize, mx.firstTailBlockCount, mx.firstTailBlockSize,
        mx.secondTailBlockCount, mx.secondTailBlockSize, mx.coreNum, mx.cubeNumBlocksN, mx.baseM, mx.nSize / 2UL};
    typename BlockPrologue::Params prologueParams{reinterpret_cast<__gm__ BType*>(weight)};
    typename BlockEpilogue::Params epilogueParams{
        y, yScale, tilingData->situ.beta, tilingData->situ.linearBeta, tilingData->situ.activateLeft,
        tilingData->situ.diagnosticStage};
    typename KernelImpl::Params params{
        asc::te::make_shape(0UL, mx.kSize, mx.nSize, static_cast<uint64_t>(mx.groupNum)),
        mmParams, schedulerParams, prologueParams, epilogueParams, groupList, mx.groupListType, mx.hasBias,
        tilingData->situ.diagnosticStage};
    KernelImpl kernel;
    kernel(params);
}

} // namespace GMSQ
