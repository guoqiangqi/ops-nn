/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_mat_mul_v3_asw_basic_demo.h
 * \brief
 */
#ifndef BATCH_MAT_MUL_V3_ASW_BASIC_DEMO_H
#define BATCH_MAT_MUL_V3_ASW_BASIC_DEMO_H

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_batch_matmul_basicAswt_demo.h"
// #include "../../../mat_mul_v3/op_kernel/arch35/block_scheduler_aswt.h"
#include "../../../common/cmct/block/block_scheduler_bmm_basic_aswt.h"

namespace BatchMatmulV3Advanced {
using namespace Cmct;
using namespace Cmct::Gemm;
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT,
          class B_LAYOUT, class C_LAYOUT, uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void BatchMatMulActKernelDemo(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM, const BatchMatMulV3BasicTilingData& tilingData)
{
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    // 定义scheduler类型 来自block_scheduler_policy.h
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = BatchMatmulBasicAswtDemo<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape, BlockScheduler,
        DispatchPolicy>;

    // 定义Fusion类型
    using FusionOp = Block::DefaultFusion<OutType, OutType>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Block::BlockEpilogueEmpty;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = MatmulShape;

    // 定义Kernel类型
    using MatmulKernel = Kernel::KernelBatchMatmulBasic<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    const BatchMatMulV3BasicTilingData* bmmTilingData_;
    bmmTilingData_ = static_cast<const BatchMatMulV3BasicTilingData*>(tilingData);
    MatMulV3BasicTilingData matmulTilingData = bmmTilingData_->matMulTilingData;

    using bacthInfo = typename MatmulKernel::BacthInfo;
    bacthInfo batchInfoParams{
        batchA1,
        batchA2,
        batchA3,
        batchA4,
        batchB1,
        batchB2,
        batchB3,
        batchB4,
        batchC1,
        batchC2,
        batchC3,
        batchC4,
        biasThreeDim,
        baseM,
        baseN,
        baseK,
        isBias,
        dbL0C};
    Params params = {
        {matmulTilingData.m, matmulTilingData.n, matmulTilingData.k, tilingData.batchDimAll}, // shape
        {aGM, bGM, cGM, biasGM}, // gm addr     
        // {matmulTiling.stepKb * matmulTiling.baseK, matmulTiling.scaleKL1, matmulTiling.nBufferNum},// L1params               
        {matmulTilingData.mL1, matmulTilingData.nL1, matmulTilingData.kL1, matmulTilingData.l1BufferNum},// L1params
        {matmulTilingData.baseM, matmulTilingData.baseN, matmulTilingData.mTailCnt, matmulTilingData.nTailCnt,
         matmulTilingData.mBaseTailSplitCnt, matmulTilingData.nBaseTailSplitCnt, matmulTilingData.mTailMain,
         matmulTilingData.nTailMain},// schParams
        batchInfoParams};// batchInfo
    MatmulKernel bmm;
    bmm(params);
}
}
#endif