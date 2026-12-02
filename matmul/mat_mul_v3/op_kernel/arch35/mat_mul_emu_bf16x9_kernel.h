/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mat_mul_emu_bf16x9_kernel.h
 * \brief FP32-emulated BF16x9 matmul kernel entry for MatMulV3 (arch3510).
 *        Dispatches to the Blaze GemmUniversal with the emu bf16x9 components:
 *        AIV split -> wks GM -> AIC 9-mmad -> wks GM -> AIV merge.
 */

#pragma once

#include "blaze/gemm/block/block_mmad_emu_bf16x9.h"
#include "blaze/gemm/block/block_scheduler_matmul_emu_bf16x9.h"
#include "blaze/gemm/kernel/kernel_matmul_emu_bf16x9.h"
#include "blaze/gemm/policy/dispatch_policy.h"

namespace MatmulV3Advanced {

template <class T1, class T2, class T3, class TB, class LA, class LB, class LC>
__aicore__ inline void MatMulEmuBf16x9Kernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
                                             const MatMulEmuBf16x9TilingData& tilingData)
{
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using LayoutND = asc::te::nd_layout_ptn;
    using LayoutDN = asc::te::dn_ext_layout_ptn;

    using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulEmuBf16Policy, float, LayoutND, float, LayoutND,
                                                float, LayoutND, float, LayoutND>;
    using MmadTransT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulEmuBf16Policy, float, LayoutDN, float, LayoutDN,
                                                     float, LayoutND, float, LayoutND>;
    using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulEmuBf16<ProblemShape>;

#define MATMUL_V3_EMU_BF16X9_DISPATCH(layoutA, layoutB)                                                                \
    do {                                                                                                               \
        using MmadT_ = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulEmuBf16Policy, float, layoutA, float, layoutB, \
                                                     float, LayoutND, float, LayoutND>;                                \
        using SchedulerT_ = Blaze::Gemm::Block::BlockSchedulerMatmulEmuBf16<ProblemShape>;                             \
        using KernelT = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, MmadT_, void, SchedulerT_>;                   \
        typename KernelT::Params params{};                                                                             \
        params.problemShape = ProblemShape{tilingData.m, tilingData.n, tilingData.k, 1};                               \
        params.biasGmAddr = (tilingData.hasBias != 0) ? biasGM : nullptr;                                              \
        params.prologueParams.aGmAddr = aGM;                                                                           \
        params.prologueParams.bGmAddr = bGM;                                                                           \
        params.prologueParams.wksGmAddr = workspaceGM;                                                                 \
        params.blockMmadParams.wksGmAddr = workspaceGM;                                                                \
        params.blockMmadParams.singleKT = tilingData.singleKT;                                                         \
        params.epilogueParams.wksGmAddr = workspaceGM;                                                                 \
        params.epilogueParams.cGmAddr = cGM;                                                                           \
        params.schedulerParams.baseM = tilingData.baseM;                                                               \
        params.schedulerParams.baseN = tilingData.baseN;                                                               \
        params.schedulerParams.baseK = tilingData.baseK;                                                               \
        params.schedulerParams.kl0 = tilingData.kl0;                                                                   \
        params.schedulerParams.accCnt = tilingData.accCnt;                                                             \
        params.schedulerParams.kSplit = tilingData.kSplit;                                                             \
        params.schedulerParams.waves = tilingData.waves;                                                               \
        params.schedulerParams.numAic = tilingData.numAic;                                                             \
        params.schedulerParams.aivLanes = tilingData.aivLanes;                                                         \
        params.schedulerParams.transA = tilingData.transX != 0;                                                        \
        params.schedulerParams.transB = tilingData.transW != 0;                                                        \
        KernelT kernel;                                                                                                \
        kernel(params);                                                                                                \
    } while (0)

    if (tilingData.transX == 0 && tilingData.transW == 0) {
        MATMUL_V3_EMU_BF16X9_DISPATCH(LayoutND, LayoutND);
    } else if (tilingData.transX == 0 && tilingData.transW != 0) {
        MATMUL_V3_EMU_BF16X9_DISPATCH(LayoutND, LayoutDN);
    } else if (tilingData.transX != 0 && tilingData.transW == 0) {
        MATMUL_V3_EMU_BF16X9_DISPATCH(LayoutDN, LayoutND);
    } else {
        MATMUL_V3_EMU_BF16X9_DISPATCH(LayoutDN, LayoutDN);
    }
#undef MATMUL_V3_EMU_BF16X9_DISPATCH
}

} // namespace MatmulV3Advanced
