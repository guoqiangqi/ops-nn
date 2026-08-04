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
 * \file rotate_quant_blaze.h
 * \brief Blaze assembly for the DAV_3510 RotateQuant kernel
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_mx_quant_group_clamp.h"
#include "blaze/gemm/block/block_mmad_matmul_b_full_load_interleaved_a_fixpipe.h"
#include "blaze/gemm/block/block_scheduler_matmul_interleaved_batch.h"
#include "blaze/gemm/kernel/kernel_matmul_fixpipe_alternating_aiv.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "rotate_quant_tiling_data.h"

namespace RotateQuantNS {

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE>
__aicore__ inline void RotateQuantBlazeKernel(GM_ADDR xGm, GM_ADDR rotGm, GM_ADDR alphaGm, GM_ADDR yGm, GM_ADDR scaleGm,
                                              const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    using AType = X_TYPE;
    using BType = X_TYPE;
    using CType = bfloat16_t;
    using BiasType = X_TYPE;
    using OutType = Y_TYPE;
    using ScaleType = SCALE_TYPE;
    using Layout = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulInterleavedBatch<ProblemShape>;
    using DispatchPolicy = Blaze::Gemm::MatmulBFullLoadInterleavedAFixpipe<>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, Layout, BType, Layout, CType, Layout,
                                                    BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueMxQuantGroupClamp<CType, OutType, ScaleType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, Scheduler>;

    typename MatmulKernel::Params params{{tilingData.M, tilingData.N, tilingData.K, tilingData.B},
                                         {xGm, rotGm},
                                         {yGm, scaleGm, alphaGm, tilingData.dstTypeMax, tilingData.invDstTypeMax,
                                          tilingData.roundMode, tilingData.scaleAlg, tilingData.hasAlpha},
                                         {tilingData.mL1, tilingData.nL1, tilingData.kL1, tilingData.baseM,
                                          tilingData.baseN, tilingData.baseK, tilingData.nKRatio}};

    MatmulKernel kernel;
    kernel(params);
}

} // namespace RotateQuantNS
