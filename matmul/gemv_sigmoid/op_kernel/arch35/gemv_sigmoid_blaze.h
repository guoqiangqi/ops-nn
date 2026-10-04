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
 * \file gemv_sigmoid_blaze.h
 * \brief
 */

#pragma once

#include "../gemv_sigmoid_tiling_data.h"
#include "blaze/gemm/block/block_mmad_gemv.h"
#include "blaze/gemm/block/block_scheduler_gemv.h"
#include "blaze/gemm/kernel/kernel_gemv_mix.h"
#include "blaze/epilogue/block/block_epilogue_sigmoid.h"

namespace GemvSigmoid {
namespace Arch35 {
template <class XType, class WeightType>
__aicore__ inline void GemvSigmoidBlazeKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR out,
                                              const GemvSigmoidTilingData& tiling)
{
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmadGemv<WeightType, XType>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGemv<ProblemShape>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSigmoid;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    typename MatmulKernel::Params params;
    params.problemShape = ProblemShape{1L, static_cast<int64_t>(tiling.n), static_cast<int64_t>(tiling.k), 1L};
    params.aGmAddr = weight;
    params.bGmAddr = x;
    params.cGmAddr = out;
    params.mmadParams.k = tiling.k;
    params.mmadParams.baseN = tiling.baseN;
    params.mmadParams.baseK = tiling.baseK;
    params.mmadParams.kL1 = tiling.kL1;
    params.mmadParams.l1Stages = tiling.l1Stages;
    params.schParams.baseN = tiling.baseN;
    params.schParams.usedCoreNum = tiling.usedCoreNum;
    MatmulKernel kernel;
    kernel(params);
}
} // namespace Arch35
} // namespace GemvSigmoid
