/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_iterbatch_broadcast.h"
#include "batch_mat_mul_v3_iterbatch_broadcast_basicapi_block_scheduler.h"

using namespace Cmct;
using namespace Cmct::Gemm;

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT>
__aicore__ inline void BatchMatMulActIterBatchBroadcastKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
    const BatchMatMulV3IterBatchBroadcastBasicTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    using BlockScheduler = BuiltInIterBatchBroadcastScheduler;

    using DispatchPolicy = MatmulIterBatchBroadcast<AscendC::Shape<_0, _0, _0, _0>, 0>;
    using BlockMmad = Block::BlockMmadBuilder<
            AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType, LayoutC,
            L1TileShape, L0TileShape, BlockScheduler, DispatchPolicy>;

    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = MatmulShape;

    using MatmulKernel =
        Kernel::KernelMatMulIterBatchBroadcast<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, tilingData.b},
        {aGM, bGM, cGM, biasGM},
        {},
        {&tilingData}
    };
    AscendC::TPipe tPipe;
    MatmulKernel mm;
    mm(params);
}
