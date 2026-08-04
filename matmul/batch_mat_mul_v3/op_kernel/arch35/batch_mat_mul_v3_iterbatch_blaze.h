/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_mat_mul_v3_iterbatch_blaze.h
 * \brief Blaze assembly for the DAV_3510 BatchMatMulV3 iterbatch kernel
 */

#pragma once

#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_iterbatch_broadcast.h"
#include "blaze/gemm/block/block_scheduler_iterbatch_broadcast.h"
#include "blaze/gemm/kernel/kernel_batch_matmul_iterbatch_broadcast.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace BatchMatMulV3Advanced {
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT>
__aicore__ inline void BatchMatMulIterBatchBlazeKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
    const BatchMatMulV3IterBatchBasicTilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using CType = C_TYPE;
    using BiasType = BIAS_TYPE;

    using Layout = AscendC::Te::NDExtLayoutPtn;
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = Layout;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using Scheduler = Blaze::Gemm::Block::BlockSchedulerIterBatchBroadcast<ProblemShape>;
    using DispatchPolicy = Blaze::Gemm::MatmulIterBatchBroadcast<false, false>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, Scheduler>;

    typename MatmulKernel::Params params{{static_cast<int64_t>(tilingData.m), static_cast<int64_t>(tilingData.n),
                                          static_cast<int64_t>(tilingData.k), static_cast<int64_t>(tilingData.b)},
                                         {aGM, bGM, cGM, biasGM},
                                         {},
                                         {tilingData.baseM, tilingData.baseN, tilingData.baseK,
                                          tilingData.iterBatchL1, tilingData.iterBatchL0,
                                          0, 0,
                                          tilingData.b, tilingData.b, tilingData.b, tilingData.b,
                                          tilingData.b, tilingData.b, tilingData.b, tilingData.b,
                                          tilingData.b, tilingData.b, tilingData.b, tilingData.b,
                                          tilingData.b, tilingData.b, tilingData.b, tilingData.b}};

    MatmulKernel kernel;
    kernel(params);
}
} // namespace BatchMatMulV3Advanced
