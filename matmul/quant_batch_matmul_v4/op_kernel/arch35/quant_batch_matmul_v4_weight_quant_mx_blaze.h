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
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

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
__aicore__ inline void InvokeWeightQuantMxBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, [[maybe_unused]] GM_ADDR y_scale,
    [[maybe_unused]] GM_ADDR x1_offset, [[maybe_unused]] GM_ADDR x2_offset, [[maybe_unused]] GM_ADDR y_offset,
    [[maybe_unused]] GM_ADDR x2_table, GM_ADDR y, [[maybe_unused]] GM_ADDR workspace, const GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData, tilingDataIn, tiling);
    RunWeightQuantMxBlazeSwat<IS_WEIGHT_NZ>(x1, x2, bias, x1_scale, x2_scale, y, tilingDataIn);
}

/*!
 * \brief scaleAB (A=E4M3 x B=E4M3, E8M0 scaleA/scaleB) MX matmul driver built on
 *        Blaze::Gemm::Block::BlockMmad<MatmulWithScaleMx> and
 *        Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit.
 *
 * The driver orchestrates the SWAT scheduler manually (the installed blaze has no GemmUniversal
 * specialization for MatmulWithScaleMx + SWAT scheduler). AIV cores have no prologue work in the
 * scaleAB scenario and return directly.
 *
 * IS_SCALEA_NZ / IS_SCALEB_NZ: two independent bits controlling the GM layout of scaleA / scaleB
 *              respectively (mixed layouts are supported, e.g. scaleA=ND + scaleB=NZ). When a bit
 *              is set the corresponding scale is pre-staged in GM with the NZ layout (scaleA:
 *              zz_layout_ptn, scaleB: nn_layout_ptn), so the GM->L1 scale copies hit the
 *              point-to-point ZZ->ZZ / NN->NN routing paths (see tensor_api/arch/cube/gm_to_l1/routing.h).
 *              The L1 side of BlockMmad<MatmulWithScaleMx> already expects scaleA=ZZ / scaleB=NN
 *              (CopyScalesInL1), so neither block mmad nor tensor API changes.
 */
template <bool IS_WEIGHT_NZ, bool IS_SCALEA_NZ, bool IS_SCALEB_NZ>
__aicore__ inline void RunScaleAbMxBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR y,
    const qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData& tilingData)
{
    if ASCEND_IS_AIV {
        return;
    }

    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using ScaleType = AscendC::fp8_e8m0_t;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_Y;

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutScaleA = asc::te::scalea_nd_layout_ptn;
    using LayoutScaleB = asc::te::scaleb_dn_layout_ptn;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<0, false, Blaze::Gemm::KernelMmadWithScaleMxWithoutBatch>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutC>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;

    static constexpr uint64_t C0_SIZE = Blaze::Gemm::IsFp4<AType>() ? Blaze::Gemm::C0_SIZE_B4 :
                                                                      Blaze::Gemm::C0_SIZE_B8;
    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<C0_SIZE>>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<C0_SIZE>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, AscendC::Std::Int<asc::te::c0_element<CType>>>;
    using LayoutScaleAFromPolicy = typename BlockMmad::DispatchPolicy::LayoutScaleA;
    using MakeLayoutScaleA = AscendC::Std::conditional_t<
        IS_SCALEA_NZ,
        asc::te::frame_layout_format<asc::te::zz_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
        AscendC::Std::conditional_t<
            AscendC::Std::is_same_v<LayoutScaleAFromPolicy, Blaze::Gemm::AutoScaleBLayout>,
            AscendC::Std::conditional_t<
                Blaze::Gemm::IsTrans<LayoutA>::value,
                asc::te::frame_layout_format<asc::te::scalea_dn_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
                asc::te::frame_layout_format<asc::te::scalea_nd_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>>,
            LayoutScaleAFromPolicy>>;
    using LayoutScaleBFromPolicy = typename BlockMmad::DispatchPolicy::LayoutScaleB;
    using MakeLayoutScaleB = AscendC::Std::conditional_t<
        IS_SCALEB_NZ,
        asc::te::frame_layout_format<asc::te::nn_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
        AscendC::Std::conditional_t<
            AscendC::Std::is_same_v<LayoutScaleBFromPolicy, Blaze::Gemm::AutoScaleBLayout>,
            AscendC::Std::conditional_t<
                Blaze::Gemm::IsTrans<LayoutB>::value,
                asc::te::frame_layout_format<asc::te::scaleb_dn_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
                asc::te::frame_layout_format<asc::te::scaleb_nd_layout_ptn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>>,
            LayoutScaleBFromPolicy>>;

    const int64_t m = static_cast<int64_t>(tilingData.m);
    const int64_t n = static_cast<int64_t>(tilingData.n);
    const int64_t k = static_cast<int64_t>(tilingData.k);
    const int64_t scaleKLen = Blaze::Gemm::CeilDiv(k, static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                              static_cast<int64_t>(Blaze::Gemm::MXFP_MULTI_BASE_SIZE);
    const bool isBias = tilingData.hasBias != 0U;

    auto gmA = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ AType*>(x1)), MakeLayoutA{}(m, k));
    auto gmScaleA = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ ScaleType*>(x1Scale)),
        MakeLayoutScaleA{}(m, scaleKLen));
    auto gmB = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ BType*>(x2)), MakeLayoutB{}(k, n));
    auto gmScaleB = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ ScaleType*>(x2Scale)),
        MakeLayoutScaleB{}(scaleKLen, n));
    auto gmBias = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ BiasType*>(bias)),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1L, n));
    auto gmC = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ CType*>(y)), MakeLayoutC{}(m, n));

    const ProblemShape problemShape{m, n, k, 1L};
    const typename BlockScheduler::Params schParams{
        tilingData.baseM, tilingData.baseN, tilingData.mTailTile, tilingData.nTailTile, tilingData.mBaseTailSplitCnt,
        tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain};
    BlockScheduler scheduler(problemShape, schParams);

    BlockMmad mmadOp;
    mmadOp.Init(problemShape,
                asc::te::shape<int64_t, int64_t, int64_t, int64_t>{
                    static_cast<int64_t>(tilingData.baseM), static_cast<int64_t>(tilingData.baseN),
                    static_cast<int64_t>(tilingData.baseK), 0L},
                typename BlockMmad::L1Params{tilingData.tileShapeKL1, tilingData.tileShapeScaleKL1,
                                             tilingData.l1BufferNum},
                isBias, false);

    const uint64_t tileNum = scheduler.GetTileCount();
    uint64_t curBlockIdx = AscendC::GetBlockIdx();
    if (curBlockIdx >= tileNum) {
        return;
    }
    for (uint64_t loopIdx = curBlockIdx; loopIdx < tileNum; loopIdx += AscendC::GetBlockNum()) {
        auto blockCoord = scheduler.GetBlockCoord(loopIdx);
        auto blockShape = scheduler.GetBlockShape(blockCoord);
        const int64_t mOffset = asc::te::get<0>(blockCoord);
        const int64_t nOffset = asc::te::get<1>(blockCoord);
        const int64_t mL1Size = asc::te::get<0>(blockShape);
        const int64_t nL1Size = asc::te::get<1>(blockShape);
        const int64_t kSize = asc::te::get<2>(blockShape);
        if (mL1Size <= 0 || nL1Size <= 0) {
            return;
        }
        constexpr int64_t kPos = 0L; // K is not split across cores.
        auto gmBlockA = gmA.slice(asc::te::make_coord(mOffset, kPos), asc::te::make_shape(mL1Size, kSize));
        auto gmBlockScaleA =
            gmScaleA.slice(asc::te::make_coord(mOffset, kPos), asc::te::make_shape(mL1Size, scaleKLen));
        auto gmBlockB = gmB.slice(asc::te::make_coord(kPos, nOffset), asc::te::make_shape(kSize, nL1Size));
        auto gmBlockScaleB =
            gmScaleB.slice(asc::te::make_coord(kPos, nOffset), asc::te::make_shape(scaleKLen, nL1Size));
        auto gmBlockBias = gmBias.slice(asc::te::make_coord(0L, nOffset), asc::te::make_shape(1L, nL1Size));
        auto gmBlockC = gmC.slice(asc::te::make_coord(mOffset, nOffset), asc::te::make_shape(mL1Size, nL1Size));
        mmadOp(gmBlockA, gmBlockB, gmBlockScaleA, gmBlockScaleB, gmBlockBias, gmBlockC, blockShape);
    }
}

template <bool IS_WEIGHT_NZ, bool IS_SCALEA_NZ, bool IS_SCALEB_NZ>
__aicore__ inline void InvokeScaleAbMxBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, [[maybe_unused]] GM_ADDR y_scale,
    [[maybe_unused]] GM_ADDR x1_offset, [[maybe_unused]] GM_ADDR x2_offset, [[maybe_unused]] GM_ADDR y_offset,
    [[maybe_unused]] GM_ADDR x2_table, GM_ADDR y, [[maybe_unused]] GM_ADDR workspace, const GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData, tilingDataIn, tiling);
    RunScaleAbMxBlazeSwat<IS_WEIGHT_NZ, IS_SCALEA_NZ, IS_SCALEB_NZ>(x1, x2, bias, x1_scale, x2_scale, y, tilingDataIn);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
