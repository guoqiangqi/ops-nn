/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * TensorAPI融合算子：QuantMatmul + Activation + DynamicQuant
 */

#pragma once

#include "kernel_operator.h"
#include "block/block_mmad.h"
#include "block/block_scheduler_policy.h"
#include "kernel/quant_matmul_mx_kernel_swat.h"
#include "tiling/quant_matmul_tiling_data.h"
#include "quant_matmul_activation_quant_tiling_data.h"
#include "block_activation_epilogue.h"
#include "block_dynamic_quant_epilogue.h"

namespace QuantMatmulActivationQuant {

template <
class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT,
Blaze::Gemm::MatMulL0C2Out MATMUL_L0C2OUT, uint64_t FUSED_OP_TYPE = 0>
__global__ __aicore__ void QuantMatmulActivationQuantKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
    const QuantMatmulActivationQuantTilingData tilingData)
{
    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    // layout 参考\ops-nn\matmul\mat_mul_v3\op_kernel\arch35\mat_mul_v3.cpp 103行
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;

    using TypeA = typename std::conditional<
        tilingData.x1Dtype == 0, fp8_e4m3fn_t,
        typename std::conditional<
            tilingData.x1Dtype == 1, fp8_e5m2_t,
            typename std::conditional<
                tilingData.x1Dtype == 2, fp4_e2m1_t, hifloat4_t>::type>::type>::type;
    
    using TypeB = typename std::conditional<
        tilingData.x2Dtype == 0, fp8_e4m3fn_t,
        typename std::conditional<
            tilingData.x2Dtype == 1, fp8_e5m2_t,
            typename std::conditional<
                tilingData.x2Dtype == 2, fp4_e2m1_t, hifloat4_t>::type>::type>::type;
    
    using TypeScaleA = typename std::conditional<
        tilingData.x1ScaleDtype == 0, float,
        typename std::conditional<
            tilingData.x1ScaleDtype == 1, bfloat16_t,
            typename std::conditional<
                tilingData.x1ScaleDtype == 2, fp8_e8m0_t, hifloat4_scale_t>::type>::type>::type;
    
    using TypeScaleB = typename std::conditional<
        tilingData.x2ScaleDtype == 0, float,
        typename std::conditional<
            tilingData.x2ScaleDtype == 1, bfloat16_t,
            typename std::conditional<
                tilingData.x2ScaleDtype == 2, fp8_e8m0_t, hifloat4_scale_t>::type>::type>::type;
    
    using TypeBias = float;
    using TypeOut = TypeA;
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
    
    using ActivationEpilogue = Block::BlockActivationEpilogue<
        TypeTemp, tilingData.activationType>;
    
    using QuantEpilogue = Block::BlockDynamicQuantEpilogue<
        TypeTemp, TypeOut, TypeOutScale, tilingData.scaleAlg, BLOCK_SIZE>;
    
    using BlockEpilogue = Block::BlockEpilogueFusion<ActivationEpilogue, QuantEpilogue>;
    
    using FusionKernelImpl = Kernel::GemmUniversal<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    
    using Params = typename FusionKernelImpl::Params;
    using BlockMmadParams = typename BlockMmad::Params;
    using L1Params = typename FusionKernelImpl::L1Params;
    using BlockSchedulerParams = typename FusionKernelImpl::BlockSchedulerParams;
    using QBMMTiling = typename FusionKernelImpl::QBMMTiling;
    using EpilogueParams = typename BlockEpilogue::Params;
    
    ProblemShape problemShape{tilingData.m, tilingData.n, tilingData.k, 1UL};
    BlockMmadParams mmadParams{x1, x2, bias, x1_scale, x2_scale};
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
    EpilogueParams epilogueParams{
        y, y_scale, workspace, 
        tilingData.axis, tilingData.scaleAlg, 
        tilingData.roundMode, tilingData.dstTypeMax};
    
    Params params{problemShape, mmadParams, l1Params, schedulerParams, qbmmParams, epilogueParams};
    FusionKernelImpl fusionKernel;
    fusionKernel(params);
}

}