/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_mix_streamk_basic_cmct.h
 * \brief ADD/MUL + x3 StreamK entry that dispatches the pure-DP scene to the Mix
 *        kernel (cube fixpipe -> shared UB -> AIV add/mul) and falls back to the
 *        original StreamK kernel (workspace GM accumulation) when SK tiles exist.
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_streamk.h"
#include "cmct/kernel/kernel_matmul_mix_streamk.h"
#include "cmct/epilogue/block_epilogue_streamk.h"
#include "cmct/epilogue/block_epilogue_streamk_fusion.h"
#include "cmct/epilogue/block_epilogue_streamk_mix_fusion.h"
#include "cmct/epilogue/block_epilogue_elementwise.h"
#include "cmct/epilogue/fusion/fusion_add.h"
#include "cmct/epilogue/fusion/fusion_mul.h"
#include "cmct/epilogue/fusion/default_fusion_op.h"
#include "block_scheduler_streamk.h"

using namespace Cmct;
using namespace Cmct::Gemm;

// MixStreamKInternal: type aliases mirroring mat_mul_streamk_basic_cmct.h.
namespace MixStreamKInternal {
// Selects the cube (fixpipe-to-UB) output type. HighPrecision (INNER_PRECISE == 0 +
// Add/Mul) makes the cube emit float so the fusion runs in the float domain; otherwise
// the cube emits the GM OutType directly. Mirrors MmOutTypeSelector in
// mat_mul_mix_basic_cmct.h.
template <int8_t InnerPrecise, uint64_t FusedOpType, class C_TYPE>
struct MmOutTypeSelector {
    static constexpr bool useFloat =
        (InnerPrecise == 0) && (FusedOpType == OP_TYPE_ADD || FusedOpType == OP_TYPE_MUL);
    using type = AscendC::Std::conditional_t<useFloat, float, C_TYPE>;
};

template <uint64_t OpType, class OutType>
struct FusionOpSelector {
    using type = Block::DefaultFusion<OutType, OutType>;
};

template <class OutType>
struct FusionOpSelector<OP_TYPE_MUL, OutType> {
    using type = Block::FusionMul<OutType, OutType>;
};

template <class OutType>
struct FusionOpSelector<OP_TYPE_ADD, OutType> {
    using type = Block::FusionAdd<OutType, OutType>;
};
} // namespace MixStreamKInternal

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          MatMulL0C2Out MATMUL_L0C2OUT, uint64_t FUSED_OP_TYPE = 0, int8_t INNER_PRECISE = 0>
__aicore__ inline void MatMulMixStreamKActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR cGM, GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tilingData,
    int64_t batch = 1, GM_ADDR x3GM = nullptr, int64_t batchX3 = 1)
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

    using BlockScheduler = BuiltInStreamKScheduler;

    using BlockMmad = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType, LayoutC,
                                              L1TileShape, L0TileShape, BlockScheduler,
                                              MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>>;

    using DispatchPolicy = MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>;
    using ProblemShape = MatmulShape;

    // Pure-DP detection: when mTileNum*nTileNum*batch == totalTileNum there is no SK
    // tile (tailMNTileNum == 0) -> safe to use the Mix UB path.
    // Also exclude the splitK scene (fp32 with skSingleCoreK>1024): the Mix path fixpipes
    // the whole single-core K to UB in one shot, which must not be split. Conservative:
    // any fp32 shape that could trigger splitSingleK falls back to the original kernel.
    constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
    constexpr uint64_t SPLIT_SINGLE_K_THRESHOLD = 1024UL;
    uint64_t mTileNum = (tilingData.m + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
    uint64_t nTileNum = (tilingData.n + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
    uint64_t totalMNTileNum = mTileNum * nTileNum * static_cast<uint64_t>(batch > 0 ? batch : 1);
    uint64_t tailMNTileNum = totalMNTileNum % tilingData.usedCoreNum;
    bool isFp32 = AscendC::IsSameType<OutType, float>::value;
    bool maySplitSingleK = isFp32 && (tilingData.skSingleCoreK > SPLIT_SINGLE_K_THRESHOLD);
    bool isPureDp = (tailMNTileNum == 0) && !maySplitSingleK;

    if (isPureDp) {
        // HighPrecision (INNER_PRECISE == 0 + Add/Mul): cube emits float (MmOutType) so the
        // fusion runs in the float domain; otherwise MmOutType == OutType.
        using MmOutType = typename MixStreamKInternal::MmOutTypeSelector<INNER_PRECISE, FUSED_OP_TYPE, OutType>::type;
        using BlockMmadMm = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, MmOutType, LayoutC, BiasType,
                                                    LayoutC, L1TileShape, L0TileShape, BlockScheduler,
                                                    MatmulMixStreamKPolicy<MATMUL_L0C2OUT, FUSED_OP_TYPE>>;
        using BlockEpilogue = Block::BlockEpilogueStreamKMixFusion<OutType, MmOutType, DispatchPolicy, INNER_PRECISE>;
        using FusedEpilogue = Block::BlockEpilogueEmpty;
        using MatmulKernel = Kernel::KernelMatmulMixStreamK<ProblemShape, BlockMmadMm, BlockEpilogue, BlockScheduler,
                                                            FUSED_OP_TYPE, OutType, MmOutType, FusedEpilogue>;
        using Params = typename MatmulKernel::Params;
        Params params = {
            {tilingData.m, tilingData.n, tilingData.k, batch}, // shape
            {aGM, bGM, cGM, biasGM, nullptr, workspaceGM},     // gm addr
            {cGM, x3GM, (x3GM != nullptr && batch > 1 && batchX3 == 1), static_cast<uint64_t>(tilingData.m)}, // epilogue
            {&tilingData}
        };
        MatmulKernel mm;
        mm(params);
    } else {
        // Contains SK tiles: keep the workspace-GM accumulation path.
        using FusionOp = typename MixStreamKInternal::FusionOpSelector<FUSED_OP_TYPE, OutType>::type;
        using BlockEpilogue = Block::BlockEpilogueStreamKFusion<float, OutType, DispatchPolicy, INNER_PRECISE>;
        using FusedEpilogue = Block::BlockEpilogueEmpty;
        using MatmulKernel = Kernel::KernelMatmulStreamK<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler,
                                                         FUSED_OP_TYPE, OutType, FusedEpilogue>;
        using Params = typename MatmulKernel::Params;
        Params params = {
            {tilingData.m, tilingData.n, tilingData.k, batch},
            {aGM, bGM, cGM, biasGM, nullptr, workspaceGM},
            {cGM, workspaceGM, x3GM, (x3GM != nullptr && batch > 1 && batchX3 == 1), static_cast<uint64_t>(tilingData.m)},
            {&tilingData}
        };
        MatmulKernel mm;
        mm(params);
    }
}
