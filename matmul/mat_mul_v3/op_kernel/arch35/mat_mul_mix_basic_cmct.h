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

template<uint64_t OpType, class OutType, class X3Type = OutType>
struct FusionOpSelector;

template<class OutType, class X3Type>
struct FusionOpSelector<OP_TYPE_MUL, OutType, X3Type> {
    using type = Block::FusionMul<OutType, X3Type>;
};

template<class OutType, class X3Type>
struct FusionOpSelector<OP_TYPE_ADD, OutType, X3Type> {
    using type = Block::FusionAdd<OutType, X3Type>;
};

template<class OutType, class X3Type>
struct FusionOpSelector<0, OutType, X3Type> {
    using type = Block::DefaultFusion<OutType, OutType>;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT,
          class B_LAYOUT, class C_LAYOUT, uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0,
          class X3_TYPE = C_TYPE, class EPILOGUE_IN_TYPE = C_TYPE>
__aicore__ inline void MatMulMixWithoutQueActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR yGM, GM_ADDR x3GM, const MatMulV3BasicTilingData& tilingData, int64_t batch = 0)
{
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using X3Type = X3_TYPE;
    using EpilogueInType = EPILOGUE_IN_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    // 定义scheduler类型 来自block_scheduler_policy.h
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, EpilogueInType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;

    // 定义Fusion类型
    using FusionOp = typename FusionOpSelector<FUSED_OP_TYPE, EpilogueInType, X3Type>::type;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Block::BlockEpilogueElementwise<L0TileShape, OutType, EpilogueInType, FusionOp>;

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

    if constexpr ((FUSED_OP_TYPE == OP_TYPE_ADD || FUSED_OP_TYPE == OP_TYPE_MUL) &&
        AscendC::IsSameType<X3Type, half>::value && AscendC::IsSameType<EpilogueInType, float>::value &&
        AscendC::IsSameType<OutType, half>::value) {
        if (AscendC::GetBlockIdx() == 0) {
            printf("[FusedMatMul][16in32out] op=%llu x3=fp16 epilogue=fp32 y=fp16 m=%u n=%u k=%u\n",
                static_cast<unsigned long long>(FUSED_OP_TYPE), tilingData.m, tilingData.n, tilingData.k);
        }
    }

    MatmulKernel mm;
    mm(params);
}
}
