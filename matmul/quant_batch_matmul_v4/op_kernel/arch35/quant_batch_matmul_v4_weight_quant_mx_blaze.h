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
 * \file quant_batch_matmul_v4_weight_quant_mx_blaze.h
 * \brief
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

// asc_lock/asc_unlock used by blaze/gemm/utils/buffer_manager.h are defined in c_api/sync/sync.h, which is not
// pulled in by the kernel_basic_intf.h include chain; include it explicitly for the scaleAB SWAT driver.
#include "c_api/sync/sync.h"

#include "blaze/gemm/kernel/kernel_matmul_mix_weight_prologue.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx_without_batch.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

/*!
 * \brief Packed argument block for the QBMMv4 kernel entry and the blaze SWAT invokers.
 *
 * All thirteen fields are the same type (GM_ADDR). Passing them as a flat parameter list
 * lets a dropped or mis-ordered argument slip past the compiler unnoticed; bundling them
 * into this plain aggregate turns any such mistake into a compile-time error. It also
 * removes the need for the [[maybe_unused]] annotations on the fields an invoker ignores.
 */
struct QbmmKernelArgs {
    GM_ADDR x1;
    GM_ADDR x2;
    GM_ADDR bias;
    GM_ADDR x1Scale;
    GM_ADDR x2Scale;
    GM_ADDR yScale;
    GM_ADDR x1Offset;
    GM_ADDR x2Offset;
    GM_ADDR yOffset;
    GM_ADDR x2Table;
    GM_ADDR y;
    GM_ADDR workspace;
    GM_ADDR tiling;
};

template <bool IS_WEIGHT_NZ>
__aicore__ inline void RunWeightQuantMxBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR y,
    const qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData& tilingData)
{
    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using ScaleAType = AscendC::fp8_e8m0_t;
    using ScaleBType = AscendC::fp8_e8m0_t;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_Y;

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutScaleA = asc::te::scalea_nd_layout_ptn;
    using LayoutScaleB = asc::te::scaleb_dn_layout_ptn;
    using LayoutBias = LayoutC;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulWithWeightQuantMx;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AscendC::Std::tuple<AType, ScaleAType>, AscendC::Std::tuple<LayoutA, LayoutScaleA>,
        AscendC::Std::tuple<BType, ScaleBType>, AscendC::Std::tuple<LayoutB, LayoutScaleB>, CType, LayoutC, BiasType,
        LayoutBias>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, BlockScheduler>;

    typename KernelImpl::Params params{
        asc::te::make_shape(static_cast<int64_t>(tilingData.m), static_cast<int64_t>(tilingData.n),
                            static_cast<int64_t>(tilingData.k)),
        {x1, x1Scale, x2Scale, y,
         asc::te::make_shape(static_cast<int64_t>(tilingData.baseM), static_cast<int64_t>(tilingData.baseN),
                             static_cast<int64_t>(tilingData.tileShapeKL1),
                             static_cast<int64_t>(tilingData.tileShapeScaleKL1)),
         asc::te::make_shape(static_cast<int64_t>(tilingData.baseM), static_cast<int64_t>(tilingData.baseN),
                             static_cast<int64_t>(tilingData.baseK)),
         tilingData.l1BufferNum, tilingData.hasBias != 0U},
        {x2, bias, tilingData.kBubSize, tilingData.nBubSize},
        {tilingData.baseM, tilingData.baseN, tilingData.mTailTile, tilingData.nTailTile, tilingData.mBaseTailSplitCnt,
         tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain}};
    KernelImpl kernel;
    kernel(params);
}

template <bool IS_WEIGHT_NZ>
__aicore__ inline void InvokeWeightQuantMxBlazeSwat(const QbmmKernelArgs& args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData, tilingDataIn,
                                args.tiling);
    RunWeightQuantMxBlazeSwat<IS_WEIGHT_NZ>(args.x1, args.x2, args.bias, args.x1Scale, args.x2Scale, args.y,
                                            tilingDataIn);
}

/*!
 * \brief scaleAB (A=E4M3 x B=E4M3, E8M0 scaleA/scaleB) MX matmul driver built on the blaze
 *        GemmUniversal specialization for MatmulWithScaleMx<KernelMmadWithScaleMxWithoutBatch>
 *        (blaze/gemm/kernel/kernel_qbmm_mx_without_batch.h).
 *
 * The framework owns the SWAT scheduler loop, the GM tensor / scale slice construction, the AIV
 * early-exit and the B-matrix L2 cache policy; this function only assembles the template types and
 * the Params aggregate (no hand-written tile loop any more). AIV cores have no prologue work in the
 * scaleAB scenario and return directly inside the framework's Run().
 *
 * IS_SCALEA_NZ / IS_SCALEB_NZ: two independent bits controlling the GM layout of scaleA / scaleB
 *              respectively (mixed layouts are supported, e.g. scaleA=ND + scaleB=NZ). When a bit
 *              is set the corresponding scale is pre-staged in GM with the NZ layout (scaleA:
 *              zz_layout_ptn, scaleB: nn_layout_ptn), so the GM->L1 scale copies hit the
 *              point-to-point ZZ->ZZ / NN->NN routing paths (see tensor_api/arch/cube/gm_to_l1/routing.h).
 *              The L1 side of BlockMmad<MatmulWithScaleMx> already expects scaleA=ZZ / scaleB=NN
 *              (CopyScalesInL1), so neither block mmad nor tensor API changes.
 *
 * LayoutScaleX injection: GemmUniversal reads the scale layout from DispatchPolicy::LayoutScaleA/B and
 *              calls that type as a MakeLayout factory. For the non-NZ case we pass AutoScaleBLayout so
 *              the framework derives the ScaleAND/ScaleBDN (TRANS dependent) wrapper itself; for the NZ
 *              case we inject the frame_layout_format<..., Int<SCALE_C0>> factory directly.
 */
template <bool IS_WEIGHT_NZ, bool IS_SCALEA_NZ, bool IS_SCALEB_NZ>
__aicore__ inline void RunScaleAbMxBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR y,
    const qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData& tilingData)
{
    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_Y;

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    // Scale layout injected into the dispatch policy. The framework calls the policy's
    // LayoutScaleX as a MakeLayout factory, so the NZ branch supplies the concrete
    // frame_layout_format<zz/nn, Int<SCALE_C0>>; the ND branch keeps AutoScaleBLayout and lets
    // the framework expand it from LayoutA/LayoutB TRANS bits.
    using PolicyScaleA = AscendC::Std::conditional_t<
        IS_SCALEA_NZ,
        asc::te::frame_layout_format<asc::te::zz_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
        Blaze::Gemm::AutoScaleBLayout>;
    using PolicyScaleB = AscendC::Std::conditional_t<
        IS_SCALEB_NZ,
        asc::te::frame_layout_format<asc::te::nn_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
        Blaze::Gemm::AutoScaleBLayout>;

    using DispatchPolicy =
        Blaze::Gemm::MatmulWithScaleMx<0, false, Blaze::Gemm::KernelMmadWithScaleMxWithoutBatch,
                                       Blaze::Gemm::L0C2UB_MODE_NONE, PolicyScaleB, PolicyScaleA>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutC>;
    using BlockScheduler =
        Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, 0, LayoutA, LayoutB, AType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    // Params field order: problemShape, mmadParams, l1Params, schParams, qbmmParams.
    // dbL0C is 1 (the hand-written driver passed dbL0C=false, i.e. no L0C ping-pong);
    // bMustHitL2 defaults to 1 (framework default).
    MatmulKernel{}(
        Params{{static_cast<int64_t>(tilingData.m), static_cast<int64_t>(tilingData.n),
                static_cast<int64_t>(tilingData.k), 1L},
               {x1, x2, y, bias, x1Scale, x2Scale},
               {tilingData.tileShapeKL1, tilingData.tileShapeScaleKL1, tilingData.l1BufferNum},
               {tilingData.baseM, tilingData.baseN, tilingData.mTailTile, tilingData.nTailTile,
                tilingData.mBaseTailSplitCnt, tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain},
               {tilingData.baseM, tilingData.baseN, tilingData.baseK, tilingData.hasBias, 1U, 1U}});
}

template <bool IS_WEIGHT_NZ, bool IS_SCALEA_NZ, bool IS_SCALEB_NZ>
__aicore__ inline void InvokeScaleAbMxBlazeSwat(const QbmmKernelArgs& args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData, tilingDataIn,
                                args.tiling);
    RunScaleAbMxBlazeSwat<IS_WEIGHT_NZ, IS_SCALEA_NZ, IS_SCALEB_NZ>(args.x1, args.x2, args.bias, args.x1Scale,
                                                                    args.x2Scale, args.y, tilingDataIn);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
