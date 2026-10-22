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
 * \file rotate_quant.h
 * \brief
 */

#pragma once

#include "blaze/attention/kernel/kernel_universal.h"
#include "blaze/attention/kernel/kernel_grouped_rotate_quant.h"
#include "blaze/attention/block/block_mmad.h"
#include "blaze/attention/block/block_scheduler_rotate_quant.h"
#include "blaze/attention/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "tensor_api/tensor.h"
#include "adv_api/matmul/matmul.h"

namespace RotateQuantNS {

struct RowMajor {};

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT, bool EnableGrouped = false>
__aicore__ inline void RotateQuantBlazeKernel(GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM, GM_ADDR scaleGM,
                                              GM_ADDR workspaceGM,
                                              const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData,
                                              GM_ADDR groupListGM = nullptr)
{
    using AType = X_TYPE;     // x: fp16/bf16
    using BType = X_TYPE;     // rot: 与 x 同 dtype
    using CType = bfloat16_t; // Fixpipe(F322BF16) 输出，epilogue 输入
    using OutType = Y_TYPE;   // fp4x2_e2m1_t / fp8_e4m3fn_t / fp8_e5m2_t
    using ScaleType = SCALE_TYPE;

    using LayoutA = C_LAYOUT;
    using LayoutB = C_LAYOUT;
    using LayoutC = C_LAYOUT;

    using AMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType, false>;
    using BMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BType, false>;
    using CMatmulType = AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::ND, CType>;
    using BiasMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, ScaleType>;

    using BlockScheduler = Blaze::Attention::Block::BlockSchedulerRotateQuant<
        AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>, EnableGrouped>;
    using DispatchPolicy = Blaze::Attention::BlockRotateQuant<Blaze::Attention::KernelRotateQuant>;
    using BlockMmad = Blaze::Attention::Block::BlockMmad<DispatchPolicy, AMatmulType, LayoutA, BMatmulType, LayoutB,
                                                         BiasMatmulType, LayoutC, CMatmulType, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<CType, OutType, ScaleType>;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using MatmulKernel = AscendC::Std::conditional_t<
        EnableGrouped,
        Blaze::Attention::Kernel::GroupedRotateQuantKernel<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>,
        Blaze::Attention::Kernel::AttentionUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>>;
    using Params = typename MatmulKernel::Params;

    typename BlockScheduler::Params schParams;
    schParams.mL1 = tilingData.mL1;
    schParams.nL1 = tilingData.nL1;
    schParams.kL1 = tilingData.kL1;
    schParams.baseM = tilingData.baseM;
    schParams.baseN = tilingData.baseN;
    schParams.baseK = tilingData.baseK;
    schParams.nKRatio = tilingData.nKRatio;
    schParams.tailML1 = tilingData.tailML1;
    schParams.dstTypeMax = tilingData.dstTypeMax;
    schParams.invDstTypeMax = tilingData.invDstTypeMax;
    schParams.axis = tilingData.axis;
    schParams.roundMode = tilingData.roundMode;
    schParams.scaleAlg = tilingData.scaleAlg;
    schParams.hasAlpha = tilingData.hasAlpha;
    schParams.trans = tilingData.trans;

    int64_t M = tilingData.M;
    int64_t N = tilingData.N;
    int64_t K = tilingData.K;
    int64_t B = tilingData.B;
    int64_t mL1 = tilingData.mL1;
    int64_t nL1 = tilingData.nL1;
    int64_t kL1 = tilingData.kL1;
    int64_t baseM = tilingData.baseM;
    int64_t baseN = tilingData.baseN;
    int64_t baseK = tilingData.baseK;

    typename BlockMmad::Params mmadParams;
    mmadParams.aGmAddr = xGM;
    mmadParams.bGmAddr = rotGM; // rot 是 MM 的 B 操作数（与 CMCT 版 {xGM, rotGM, alphaGM} 一致）
    mmadParams.cGmAddr = alphaGM;
    mmadParams.problemShape = {M, N, K, B};
    mmadParams.tileL1 = {mL1, nL1, kL1, 1};
    mmadParams.tileL0 = {baseM, baseN, baseK, 1};
    mmadParams.b = B;

    typename BlockEpilogue::Params epilogueParams;
    epilogueParams.outGmAddr = yGM;
    epilogueParams.scaleGmAddr = scaleGM;
    // problemShape/alpha/needClamp/axis/roundMode/scaleAlg/dstTypeMax/invDstTypeMax 由 kernel Run 填充

    Params params;
    params.problemShape = {M, N, K, B};
    params.mmadParams = mmadParams;
    params.epilogueParams = epilogueParams;
    params.schParams = schParams;
    if constexpr (EnableGrouped) {
        params.groupParams = {groupListGM, tilingData.groupNum, tilingData.groupListType};
    }

    MatmulKernel mm;
    mm(params);
}
} // namespace RotateQuantNS
