/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * TensorAPI融合算子：QBMM + GELU + DynamicMXQuant
 */

#pragma once

#include "kernel_operator.h"
#include "block/block_mmad.h"
#include "block/block_scheduler_policy.h"
#include "kernel/quant_matmul_mx_kernel_swat.h"
#include "tiling/quant_matmul_tiling_data.h"
#include "qbmm_gelu_quant_fusion_tiling_data.h"
#include "block_gelu_epilogue.h"
#include "block_dynamic_mx_quant_epilogue.h"

namespace QbmmGeluQuantFusion {

template <bool TransA, bool TransB, uint64_t BUFFER_NUM = 2UL>
__global__ __aicore__ void QbmmGeluQuantFusionKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
    const QbmmGeluQuantFusionTilingData tilingData)
{
    using TypeA = fp8_e4m3fn_t;
    using TypeB = fp8_e4m3fn_t;
    using TypeScaleA = fp8_e8m0_t;
    using TypeScaleB = fp8_e8m0_t;
    using TypeOut = fp8_e4m3fn_t;
    using TypeOutScale = fp8_e8m0_t;
    using TypeTemp = bfloat16_t;
    
    constexpr int32_t SCALE_C0 = 2;
    constexpr uint64_t BLOCK_SIZE = 32;
    
    using LayoutA = typename AscendC::Te::FrameLayoutFormat<
        AscendC::Std::conditional_t<TransA, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>>;
    using LayoutB = typename AscendC::Te::FrameLayoutFormat<
        AscendC::Std::conditional_t<TransB, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>>;
    using LayoutScaleA = typename AscendC::Te::FrameLayoutFormat<
        AscendC::Std::conditional_t<TransA, AscendC::Te::ScaleADNLayoutPtn, AscendC::Te::ScaleANDLayoutPtn>,
        AscendC::Std::Int<SCALE_C0>>;
    using LayoutScaleB = typename AscendC::Te::FrameLayoutFormat<
        AscendC::Std::conditional_t<TransB, AscendC::Te::ScaleBDNLayoutPtn, AscendC::Te::ScaleBNDLayoutPtn>,
        AscendC::Std::Int<SCALE_C0>>;
    
    using BlockScheduler = QuantMatmulMxSwatScheduler<NO_FULL_LOAD_MODE>;
    using DispatchPolicy = QuantMatmulMxMultiBlockWithSwat<NO_FULL_LOAD_MODE, BUFFER_NUM>;
    using ProblemShape = MatmulShape;
    
    using BlockMmad = Block::BlockMmad<
        DispatchPolicy,
        AscendC::Std::tuple<TypeA, TypeScaleA>, AscendC::Std::tuple<LayoutA, LayoutScaleA>,
        AscendC::Std::tuple<TypeB, TypeScaleB>, AscendC::Std::tuple<LayoutB, LayoutScaleB>,
        TypeTemp, AscendC::Te::NDExtLayoutPtn>;
    
    using BlockEpilogue = Block::BlockEpilogueFusion<
        BlockGeluEpilogue<TypeTemp>,
        BlockDynamicMxQuantEpilogue<TypeTemp, TypeOut, TypeOutScale, BLOCK_SIZE>>;
    
    using FusionKernelImpl = Kernel::GemmUniversal<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    
    using Params = typename FusionKernelImpl::Params;
    using BlockMmadParams = typename BlockMmad::Params;
    using L1Params = typename FusionKernelImpl::L1Params;
    using BlockSchedulerParams = typename FusionKernelImpl::BlockSchedulerParams;
    using QBMMTiling = typename FusionKernelImpl::QBMMTiling;
    using EpilogueParams = typename BlockEpilogue::Params;
    
    ProblemShape problemShape{tilingData.m, tilingData.n, tilingData.k, 1UL};
    BlockMmadParams mmadParams{x1, x2, nullptr, x1_scale, x2_scale};
    L1Params l1Params{
        static_cast<uint64_t>(tilingData.stepK) * tilingData.baseK,
        tilingData.scaleKL1};
    BlockSchedulerParams schedulerParams{
        tilingData.baseM, tilingData.baseN,
        tilingData.mTailTile, tilingData.nTailTile,
        tilingData.mBaseTailSplitCnt, tilingData.nBaseTailSplitCnt,
        tilingData.mTailMain, tilingData.nTailMain};
    QBMMTiling qbmmParams{
        tilingData.baseM, tilingData.baseN, tilingData.baseK,
        tilingData.dbL0c};
    EpilogueParams epilogueParams{y, y_scale, workspace, tilingData.blockSize};
    
    Params params{problemShape, mmadParams, l1Params, schedulerParams, qbmmParams, epilogueParams};
    FusionKernelImpl fusionKernel;
    fusionKernel(params);
}

}