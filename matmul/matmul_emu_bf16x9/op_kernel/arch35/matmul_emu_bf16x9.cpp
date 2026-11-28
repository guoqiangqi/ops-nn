/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 路径: 仅 Arch3510 (Ascend950/350), Blaze wks 中转 bf16x9 kernel
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include "kernel_operator.h"
#include "matmul_emu_bf16x9_tiling_key.h"
#include "../matmul_emu_bf16x9_tiling_data.h"
#include "blaze/gemm/kernel/kernel_matmul_emu_bf16x9.h"
#include "blaze/gemm/block/block_scheduler_matmul_emu_bf16x9.h"

using namespace AscendC;

using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using LayoutND = asc::te::nd_layout_ptn;
using LayoutDN = asc::te::dn_ext_layout_ptn;

// 转置源走 dn 装载: blockmmad 按 nd/dn 搬入时转 nz/zn (参考
// block_mmad_matmul_emu_split_weight.h 的 layout 选型)。
#define MATMUL_EMU_BF16X9_DISPATCH(layoutA, layoutB)                                                                  \
    do {                                                                                                              \
        using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulEmuBf16Policy, float, layoutA, float, layoutB, \
                                                    float, LayoutND, float, LayoutND>;                                \
        using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulEmuBf16<ProblemShape>;                             \
        using KernelT = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, MmadT, void, SchedulerT>;                    \
        typename KernelT::Params params{};                                                                            \
        params.problemShape = ProblemShape{tilingData.m, tilingData.n, tilingData.k, 1};                              \
        params.prologueParams.aGmAddr = x;                                                                            \
        params.prologueParams.bGmAddr = w;                                                                            \
        params.prologueParams.wksGmAddr = workspace;                                                                  \
        params.blockMmadParams.wksGmAddr = workspace;                                                                 \
        params.blockMmadParams.singleKT = tilingData.singleKT;                                                        \
        params.epilogueParams.wksGmAddr = workspace;                                                                  \
        params.epilogueParams.cGmAddr = y;                                                                            \
        params.schedulerParams.baseM = tilingData.baseM;                                                              \
        params.schedulerParams.baseN = tilingData.baseN;                                                              \
        params.schedulerParams.baseK = tilingData.baseK;                                                              \
        params.schedulerParams.kSplit = tilingData.kSplit;                                                            \
        params.schedulerParams.waves = tilingData.waves;                                                              \
        params.schedulerParams.numAic = tilingData.numAic;                                                            \
        params.schedulerParams.aivLanes = tilingData.aivLanes;                                                        \
        params.schedulerParams.transA = tilingData.transX != 0;                                                       \
        params.schedulerParams.transB = tilingData.transW != 0;                                                       \
        KernelT kernel;                                                                                               \
        kernel(params);                                                                                               \
    } while (0)

template <int8_t A_TRANS, int8_t B_TRANS>
__global__ __aicore__ void matmul_emu_bf16x9(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                             GM_ADDR tilingGm)
{
    REGISTER_TILING_DEFAULT(MatmulEmuBf16x9TilingData);
    AscendC::InitSocState();
    GET_TILING_DATA_WITH_STRUCT(MatmulEmuBf16x9TilingData, tilingData, tilingGm);

    constexpr bool aTran = (A_TRANS == MATMUL_EMU_BF16X9_TRANS);
    constexpr bool bTran = (B_TRANS == MATMUL_EMU_BF16X9_TRANS);

    using layoutA = AscendC::Std::conditional_t<aTran, LayoutDN, LayoutND>;
    using layoutB = AscendC::Std::conditional_t<bTran, LayoutDN, LayoutND>;
    MATMUL_EMU_BF16X9_DISPATCH(layoutA, layoutB);
}

#endif
