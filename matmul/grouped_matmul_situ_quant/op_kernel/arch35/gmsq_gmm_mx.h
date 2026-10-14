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
 * \brief MXFP8(E4M3) x MXFP4(E2M1) grouped-matmul stage of GMSQ.
 *
 * This is deliberately a thin adapter over the ops-tensor MX A8W4 component.
 * scaleA and scaleB are E8M0 block scales (one scale per 32 K values).  The
 * component writes BF16 directly to the existing Situ/dynamic-quant stage.
 */
#pragma once

#include "kernel_operator.h"
#include "tensor_api/tensor.h"
#include "blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h"
#include "grouped_matmul_situ_quant_tiling_data.h"

namespace GMSQ {

__aicore__ inline void InvokeGmmSituQuantStage1Mx(GM_ADDR x, GM_ADDR weight, GM_ADDR scaleB, GM_ADDR scaleA,
                                                   GM_ADDR groupList, GM_ADDR userWorkspace,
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
    using BlockPrologue = Blaze::Gemm::Kernel::GroupedWeightPrologueMx<AType, BType, BiasType>;
    // false means all expert weights are stored in one continuous tensor.
    using KernelImpl = Blaze::Gemm::Kernel::GmmWeightQuantMxKernel<ProblemShape, BlockMmad, BlockScheduler, void,
                                                                   BlockPrologue, false>;

    const auto& mx = tilingData->mxGmm;
    GM_ADDR output = userWorkspace + tilingData->workspace.gmmOutOffsetBytes;
    typename BlockMmad::Params mmParams{x, scaleA, scaleB, nullptr, output};
    typename BlockScheduler::Params schedulerParams{
        mx.mainBlockCount, mx.mainBlockSize, mx.firstTailBlockCount, mx.firstTailBlockSize,
        mx.secondTailBlockCount, mx.secondTailBlockSize, mx.coreNum, mx.cubeNumBlocksN, mx.baseM, mx.nSize};
    typename BlockPrologue::Params prologueParams{reinterpret_cast<__gm__ BType*>(weight)};
    typename KernelImpl::Params params{
        asc::te::make_shape(0UL, mx.kSize, mx.nSize, static_cast<uint64_t>(mx.groupNum)),
        mmParams, schedulerParams, prologueParams, groupList, mx.groupListType, mx.hasBias};
    KernelImpl kernel;
    kernel(params);
}

} // namespace GMSQ
