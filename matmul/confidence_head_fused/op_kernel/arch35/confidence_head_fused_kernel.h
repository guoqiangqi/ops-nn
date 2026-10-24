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
 * \file confidence_head_fused_kernel.h
 * \brief Kernel entry wrapper for ConfidenceHeadFused.
 */

#ifndef CONFIDENCE_HEAD_FUSED_KERNEL_H
#define CONFIDENCE_HEAD_FUSED_KERNEL_H

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "blaze/gemm/utils/common_utils.h"
#include "tensor_api/tensor.h"
#include "confidence_head_fused_tiling_data.h"
#include "confidence_head_fused_kernel_tiling_key.h"
#include "blaze/gemm/policy/confidence_head_fused_policy.h"
#include "blaze/gemm/block/block_mmad_confidence_head_fused.h"
#include "blaze/gemm/block/block_scheduler_confidence_head_fused.h"
#include "blaze/epilogue/block/block_epilogue_confidence_head_fused.h"
#include "blaze/gemm/kernel/kernel_confidence_head_fused_mix.h"

namespace CHF {

template <int8_t TilingKey, class HiddenType, class WeightType, class OutType>
__aicore__ inline void ConfidenceHeadFusedKernel(GM_ADDR hidden, GM_ADDR weight, GM_ADDR markovEmb, GM_ADDR temperature,
                                                 GM_ADDR bias, GM_ADDR out, GM_ADDR workspace,
                                                 const ConfidenceHeadFusedTilingData* tiling)
{
    static_assert(TilingKey == CONFIDENCE_HEAD_FUSED_NO_MARKOV || TilingKey == CONFIDENCE_HEAD_FUSED_WITH_MARKOV,
                  "Unsupported ConfidenceHeadFused tiling key.");
    constexpr bool HAS_MARKOV = TilingKey == CONFIDENCE_HEAD_FUSED_WITH_MARKOV;
    (void)workspace;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::dn_ext_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using BlockScheduler = Blaze::Gemm::Block::ConfidenceHeadFusedScheduler<ProblemShape>;
    using BlockMmad = Blaze::Gemm::Block::ConfidenceHeadFusedBlock<HAS_MARKOV, WeightType, LayoutA, HiddenType, LayoutB,
                                                                   float, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueConfidenceHeadFused<float, OutType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params;
    params.problemShape = ProblemShape{1L, static_cast<int64_t>(tiling->params.n),
                                       static_cast<int64_t>(tiling->params.kEmbed),
                                       static_cast<int64_t>(tiling->params.kMarkov)};

    params.weightGmAddr = weight;
    params.hiddenGmAddr = hidden;
    params.markovGmAddr = markovEmb;
    params.mmadParams.kEmbed = tiling->params.kEmbed;
    params.mmadParams.kMarkov = HAS_MARKOV ? tiling->params.kMarkov : 0U;
    params.mmadParams.baseN = tiling->cubeTiling.baseN;
    params.mmadParams.baseK = tiling->cubeTiling.baseK;
    params.mmadParams.kL1 = tiling->cubeTiling.kL1;
    params.mmadParams.l1Stages = tiling->cubeTiling.l1BufferNum;
    params.mmadParams.l0cStages = Blaze::Gemm::DOUBLE_BUFFER_COUNT;
    params.mmadParams.biasGmAddr = tiling->params.hasBias != 0 ? bias : nullptr;

    params.epilogueParams.outputGmAddr = out;
    params.epilogueParams.problemShape = params.problemShape;
    params.epilogueParams.baseN = tiling->cubeTiling.baseN;
    params.epilogueParams.temperatureGmAddr = temperature;
    params.epilogueParams.biasGmAddr = bias;
    params.epilogueParams.hasBias = tiling->params.hasBias != 0;
    params.epilogueParams.lowLimit = tiling->params.lowLimit;
    params.epilogueParams.highLimit = tiling->params.highLimit;
    params.epilogueParams.hasLowLimit = tiling->params.hasLowLimit != 0;
    params.epilogueParams.hasHighLimit = tiling->params.hasHighLimit != 0;
    params.epilogueParams.biasN = tiling->params.biasN;

    params.schParams.baseN = tiling->cubeTiling.baseN;
    params.schParams.usedCoreNum = tiling->params.usedCoreNum;
    params.schParams.biasN = tiling->params.hasBias != 0 ? tiling->params.biasN : 0U;

    MatmulKernel kernel;
    kernel(params);
}

} // namespace CHF

#endif // CONFIDENCE_HEAD_FUSED_KERNEL_H
