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
 * \file mat_mul_mix_basic_cmct.h
 * \brief
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_mix_without_que.h"
#include "block_scheduler_aswt.h"

namespace MatmulV3Advanced {
using namespace Cmct;
using namespace Cmct::Gemm;

template<uint64_t OpType, class MmOutType, class X3Type = MmOutType>
struct FusionOpSelector;

template<class MmOutType, class X3Type>
struct FusionOpSelector<OP_TYPE_MUL, MmOutType, X3Type> {
    using type = Block::FusionMul<MmOutType, MmOutType, X3Type>;
};

template<class MmOutType, class X3Type>
struct FusionOpSelector<OP_TYPE_ADD, MmOutType, X3Type> {
    using type = Block::FusionAdd<MmOutType, MmOutType, X3Type>;
};

template<class MmOutType, class X3Type>
struct FusionOpSelector<0, MmOutType, X3Type> {
    using type = Block::DefaultFusion<MmOutType, MmOutType>;
};

// 1. 将核心计算逻辑提取为独立的模板函数，将 OutType 作为模板参数
template <class MMOUT_Type, class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
          class A_LAYOUT, class B_LAYOUT, class C_LAYOUT, uint64_t FULL_LOAD_MODE, uint64_t FUSED_OP_TYPE>
__aicore__ inline void ExecuteMatMulMix(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR yGM, GM_ADDR x3GM, const MatMulV3BasicTilingData& tilingData, int64_t batch) 
{
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using MmOutType = MMOUT_Type;
    
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    // 定义scheduler类型 来自block_scheduler_policy.h
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, MmOutType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape, BlockScheduler,
        DispatchPolicy>;

    // 定义Fusion类型（XType=C_TYPE：x3 在 GM 上始终是低精度）
    using FusionOp = typename FusionOpSelector<FUSED_OP_TYPE, MmOutType, C_TYPE>::type;

    // 定义BlockEpilogue类型：
    //   DataTypeOut = OutType   (=C_TYPE，GM 输出精度，与 x3 一致)
    //   DataTypeIn  = MmOutType (cube → UB 的精度，升精度时是 float)
    using BlockEpilogue = Block::BlockEpilogueElementwise<L0TileShape, OutType, MmOutType, FusionOp>;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = MatmulShape;

    // 定义Kernel类型
    using MatmulKernel = Kernel::KernelMatmulMixWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch}, // shape
        {aGM, bGM, yGM, biasGM},                           // gm addr
        {yGM, {x3GM}},                                     // epilogue and fusion args
        {&tilingData}};

    MatmulKernel mm;
    mm(params);
}

// 2. 外部入口函数：负责在运行时根据 innerPrecise 进行分发
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT,
          class B_LAYOUT, class C_LAYOUT, uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void MatMulMixWithoutQueActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR yGM, GM_ADDR x3GM, const MatMulV3BasicTilingData& tilingData, int64_t batch = 0)
{
    // todo 运行时变量：后续改成从 tilingData 中获取
    bool innerPrecise = true; 
    if (innerPrecise) {
        ExecuteMatMulMix<float, A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, A_LAYOUT, B_LAYOUT, C_LAYOUT, FULL_LOAD_MODE, FUSED_OP_TYPE>(
            aGM, bGM, biasGM, yGM, x3GM, tilingData, batch);
    } else {
        ExecuteMatMulMix<C_TYPE, A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, A_LAYOUT, B_LAYOUT, C_LAYOUT, FULL_LOAD_MODE, FUSED_OP_TYPE>(
            aGM, bGM, biasGM, yGM, x3GM, tilingData, batch);
    }
}

} // namespace MatmulV3Advanced