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
 * \file flat_quant.h
 * \brief
 */

#pragma once

#include "blaze/attention/kernel/kernel_universal.h"
#include "blaze/attention/block/block_mmad.h"
#include "blaze/attention/block/block_scheduler_flat_quant.h"
#include "blaze/attention/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_flat_quant.h"
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#include "blaze/epilogue/block/block_epilogue_flat_quant_hif4.h"
#endif
#include "blaze/epilogue/fusion/default_fusion_op.h"
#include "tensor_api/tensor.h"

namespace FlatQuantNS {

// Blaze kernel capTag 别名（EpilogueSelector 使用）
constexpr uint64_t TPL_CAP_MXFP = 0;
constexpr uint64_t TPL_CAP_HIF4 = 1;

// EpilogueSelector: CAP_TAG == TPL_CAP_HIF4 时选择 hif4 epilogue（仅 v121(9201/9202) 可用），
// 其余选择 mxfp epilogue。两个 epilogue 消费的 x 均来自 BlockMmad Fixpipe 写入 UB 头部的数据
// （block_mmad_flat_quant.h 中 UB dst 固定为 bfloat16_t，与输入 X_TYPE 无关），hif4 epilogue
// 按固定 bfloat16 消费，故此处显式传入 bfloat16_t 保证与 UB 实际布局一致。
// HIF4 偏特化由 __NPU_ARCH__ 守卫，3510 编译不会引用 hif4 epilogue。
template <uint64_t CAP_TAG, class AType, class OutType, class ScaleType>
struct EpilogueSelector {
    using type = Blaze::Epilogue::Block::BlockEpilogueFlatQuant<AType, OutType, ScaleType>;
};
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
template <class AType, class OutType, class ScaleType>
struct EpilogueSelector<TPL_CAP_HIF4, AType, OutType, ScaleType> {
    using type = Blaze::Epilogue::Block::BlockEpilogueFlatQuantHif4<bfloat16_t, OutType, ScaleType>;
};
#endif

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT, uint64_t CAP_TAG = TPL_CAP_MXFP>
__aicore__ inline void FlatQuantBlazeKernel(GM_ADDR aGM, GM_ADDR p1GM, GM_ADDR p2GM, GM_ADDR cGM, GM_ADDR scaleGM,
                                            GM_ADDR workspaceGM, const FlatQuantTilingData& tilingData)
{
    using AType = X_TYPE;
    using BType = X_TYPE;
    using BiasType = SCALE_TYPE;
    using OutType = Y_TYPE;

    using LayoutA = C_LAYOUT;
    using LayoutB = C_LAYOUT;
    using LayoutC = C_LAYOUT;

    using AMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType, false>;
    using BMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BType, false>;
    using CMatmulType = AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::ND, OutType>;
    using BiasMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BiasType>;

    using BlockScheduler = Blaze::Attention::Block::BlockSchedulerFlatQuant<
        asc::te::shape<int64_t, int64_t, int64_t, int64_t>>;
    using DispatchPolicy = Blaze::Attention::BlockFlatQuant<Blaze::Attention::KernelFlatQuant>;
    using BlockMmad = Blaze::Attention::Block::BlockMmad<DispatchPolicy, AMatmulType, LayoutA, BMatmulType, LayoutB,
                                                         BiasMatmulType, LayoutC, CMatmulType, LayoutC>;
    using BlockEpilogue = typename EpilogueSelector<CAP_TAG, AType, OutType, BiasType>::type;
    using FusionOp = Blaze::Epilogue::Fusion::DefaultFusion<OutType, AType>;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using MatmulKernel = Blaze::Attention::Kernel::AttentionUniversal<ProblemShape, BlockMmad, BlockEpilogue,
                                                                      BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    typename BlockScheduler::Params schParams;
    schParams.iterBatch = tilingData.iterBatch;
    schParams.dstTypeMax = tilingData.dstTypeMax;
    schParams.invDstTypeMax = tilingData.invDstTypeMax;

    constexpr int64_t BASE_K = 64;
    int64_t M = tilingData.M;
    int64_t N = tilingData.N;
    int64_t K = tilingData.K;
    int64_t iterBatch = tilingData.iterBatch;

    Params params = {{M, N, N, K},
                     {aGM,
                      p1GM,
                      p2GM,
                      {M, N, N, K},
                      {M * iterBatch, N, N, iterBatch},
                      {M * iterBatch, N, BASE_K, 1},
                      tilingData.hasP2 == 1},
                     {cGM, scaleGM, {M, N, N, K}, tilingData.dstTypeMax, tilingData.invDstTypeMax},
                     schParams};

    MatmulKernel mm;
    mm(params);
}
} // namespace FlatQuantNS
