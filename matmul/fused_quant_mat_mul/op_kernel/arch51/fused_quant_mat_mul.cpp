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
 * \file fused_quant_mat_mul.cpp
 * \brief 5162 (arch51) FusedQuantMatMul: Blaze quant kernel (A8W8) with inline (随路) activation.
 *        Supports F_OPTYPE_NONE / RELU / GELU_ERF / GELU_TANH / SILU / SIGMOID (no SWIGLU).
 */
#include "../../inc/macro.h"
#include "../arch35/fused_quant_mat_mul_tilingkey.h"
#include "../../../quant_batch_matmul_v3/arch35/quant_batch_matmul_v3_tiling_data.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/block/block_mmad_a8w8_fixpipe_quant.h"
#include "blaze/gemm/block/arch51/block_mmad_qbmm_fix_basic.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/kernel/kernel_qbmm_cube.h"

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

// Map the op's F_OPTYPE_* to the arch51 quant schedule tag carrying the inline activation.
template <int TPL_OPTYPE>
struct FqmmSchedule;
template <>
struct FqmmSchedule<F_OPTYPE_NONE> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuant;
};
template <>
struct FqmmSchedule<F_OPTYPE_RELU> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuantRelu;
};
template <>
struct FqmmSchedule<F_OPTYPE_GELU_ERF> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuantGelu;
};
template <>
struct FqmmSchedule<F_OPTYPE_GELU_TANH> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuantGelu;
};
template <>
struct FqmmSchedule<F_OPTYPE_SILU> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuantSilu;
};
// SWIGLU needs a gate operand + vector epilogue (not the 5162 inline model). The kernel still has to
// instantiate for the op-wide TPL list; the arch51 host tiling rejects SWIGLU so this path is never taken.
template <>
struct FqmmSchedule<F_OPTYPE_SWIGLU> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuant;
};
template <>
struct FqmmSchedule<F_OPTYPE_SIGMOID> {
    using Type = Blaze::Gemm::KernelMmadWithScaleFixpipeQuantSigmoid;
};

template <int8_t TPL_ATRANS, int8_t TPL_BTRANS, int8_t TPL_BATCHMODE, int8_t TPL_KERNELTYPE, int8_t TPL_OPTYPE>
__global__ __aicore__ void fused_quant_mat_mul(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale,
                                               GM_ADDR yScale, GM_ADDR x1Offset, GM_ADDR x2Offset, GM_ADDR yOffset,
                                               GM_ADDR x2Table, GM_ADDR x3, GM_ADDR y, GM_ADDR workSpace,
                                               GM_ADDR tiling)
{
    if (workSpace == nullptr) {
        return;
    }
    AscendC::InitSocState();
    (void)yScale;
    (void)x1Offset;
    (void)x2Offset;
    (void)yOffset;
    (void)x2Table;
    (void)x3;

    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using OutType = DTYPE_Y;
    using BiasType = DTYPE_BIAS;
    using X2ScaleType = DTYPE_X2_SCALE;
    using aLayout = asc::te::nd_ext_layout_ptn;
    using bLayout = asc::te::nd_ext_layout_ptn;
    using cLayout = asc::te::nd_ext_layout_ptn;

    using ScheduleType = typename FqmmSchedule<TPL_OPTYPE>::Type;
    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<0, false, ScheduleType>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, 0, aLayout, bLayout,
                                                                                AType>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, aLayout,
                                                    AscendC::Std::tuple<BType, X2ScaleType>, bLayout, OutType, cLayout,
                                                    BiasType, cLayout>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using QBMMTiling = typename MatmulKernel::QBMMTiling;

    const __gm__ DequantBmm::QuantBatchMatmulV3BasicAPITilingData*
        td = reinterpret_cast<const __gm__ DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tiling);

    QBMMTiling qbmmParams{
        static_cast<uint32_t>(td->params.batchA1),      static_cast<uint32_t>(td->params.batchA2),
        static_cast<uint32_t>(td->params.batchA3),      static_cast<uint32_t>(td->params.batchA4),
        static_cast<uint32_t>(td->params.batchB1),      static_cast<uint32_t>(td->params.batchB2),
        static_cast<uint32_t>(td->params.batchB3),      static_cast<uint32_t>(td->params.batchB4),
        static_cast<uint32_t>(td->params.batchC1),      static_cast<uint32_t>(td->params.batchC2),
        static_cast<uint32_t>(td->params.batchC3),      static_cast<uint32_t>(td->params.batchC4),
        static_cast<uint32_t>(td->params.biasThreeDim), static_cast<uint32_t>(td->params.x1QuantMode),
        static_cast<uint32_t>(td->params.x2QuantMode),  static_cast<uint32_t>(td->matmulTiling.kAL1),
        static_cast<uint32_t>(td->matmulTiling.kBL1),   static_cast<uint32_t>(td->matmulTiling.nBufferNum),
        static_cast<uint32_t>(td->matmulTiling.baseM),  static_cast<uint32_t>(td->matmulTiling.baseN),
        static_cast<uint32_t>(td->matmulTiling.baseK),  static_cast<uint32_t>(td->matmulTiling.isBias),
        static_cast<uint32_t>(td->matmulTiling.dbL0C),  static_cast<uint32_t>(td->matmulTiling.weightMustHitL2)};
    Params params{
        {static_cast<int64_t>(td->matmulTiling.m), static_cast<int64_t>(td->matmulTiling.n),
         static_cast<int64_t>(td->matmulTiling.k), static_cast<int64_t>(td->params.batchC)},
        {x1, x2, y, bias, x1Scale, x2Scale},
        {static_cast<int64_t>(td->matmulTiling.baseM), static_cast<int64_t>(td->matmulTiling.baseN),
         static_cast<int64_t>(td->adaptiveSlidingWin.mTailTile), static_cast<int64_t>(td->adaptiveSlidingWin.nTailTile),
         static_cast<int64_t>(td->adaptiveSlidingWin.mBaseTailSplitCnt),
         static_cast<int64_t>(td->adaptiveSlidingWin.nBaseTailSplitCnt),
         static_cast<int64_t>(td->adaptiveSlidingWin.mTailMain),
         static_cast<int64_t>(td->adaptiveSlidingWin.nTailMain)},
        qbmmParams};
    MatmulKernel{}(params);
}
