/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_asw_cmct.h
 * \brief cmct 装配入口，使用 BlockMmadA16W8FixpipeQuant 替代手写 ASW CustomMmad。
 *        对齐 quant_batch_matmul_v3 的 qbmm_cube_basic_api_cmct.h 模式：
 *        Scheduler=QuantBatchMatmulV3Scheduler, Dispatch=MatmulA16W8,
 *        Block=BlockMmadA16W8FixpipeQuant, Epilogue=BlockEpilogueEmpty,
 *        Kernel=QuantMmBatchCube。
 */

#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_empty.h"
#include "cmct/block/block_mmad_a16w8_fixpipe_quant.h"
#include "cmct/kernel/kernel_qbmm_cube.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../weight_quant_batch_matmul_v2_constant.h"
#include "../tool.h"

namespace WeightQuantBatchMatmulV2::Arch35 {
using namespace Cmct;
using namespace Cmct::Gemm;

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernelCmct(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR bias, GM_ADDR y,
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams& tilingData)
{
    if ASCEND_IS_AIV {
        return;
    }

    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType = xType;
    using BType = wType;
    using BiasType = biasType;
    using OutType = yType;
    using X2ScaleType = uint64_t;

    using aLayout = std::conditional_t<aTrans, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<bTrans, layout::ColumnMajor, layout::RowMajor>;
    using cLayout = layout::RowMajor;

    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = MatmulShape;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<0>;
    using DispatchPolicy = MatmulA16W8<AscendC::Shape<_0, _0, _0, _0>, 0>;
    using BlockMmad = Block::BlockMmadA16W8FixpipeQuant<DispatchPolicy, L1TileShape, L0TileShape, AType, aLayout, BType,
                                                        bLayout, OutType, cLayout, BiasType, cLayout, X2ScaleType>;
    using MatmulKernel = Cmct::Gemm::Kernel::QuantMmBatchCube<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler,
                                                              false>;
    using Params = typename MatmulKernel::Params;

    const auto& matmulTiling = tilingData.matmulTiling;
    const auto& params = tilingData.params;

    constexpr uint32_t x2QuantMode = (antiQuantType == QuantType::PER_CHANNEL)
                                         ? static_cast<uint32_t>(QuantBatchMatmul::QuantMode::PERCHANNEL_MODE)
                                         : static_cast<uint32_t>(QuantBatchMatmul::QuantMode::PERTENSOR_MODE);

    uint32_t kAL1 = static_cast<uint32_t>(matmulTiling.stepKa) * static_cast<uint32_t>(matmulTiling.baseK);
    uint32_t kBL1 = static_cast<uint32_t>(matmulTiling.stepKb) * static_cast<uint32_t>(matmulTiling.baseK);

    using QBMMTiling = typename MatmulKernel::QBMMTiling;
    QBMMTiling qbmmParams{static_cast<uint32_t>(params.batchA1),
                          static_cast<uint32_t>(params.batchA2),
                          static_cast<uint32_t>(params.batchA3),
                          static_cast<uint32_t>(params.batchA4),
                          static_cast<uint32_t>(params.batchB1),
                          static_cast<uint32_t>(params.batchB2),
                          static_cast<uint32_t>(params.batchB3),
                          static_cast<uint32_t>(params.batchB4),
                          static_cast<uint32_t>(params.batchC1),
                          static_cast<uint32_t>(params.batchC2),
                          static_cast<uint32_t>(params.batchC3),
                          static_cast<uint32_t>(params.batchC4),
                          static_cast<uint32_t>(params.biasWithBatch),
                          static_cast<uint32_t>(QuantBatchMatmul::QuantMode::DEFAULT),
                          x2QuantMode,
                          kAL1,
                          kBL1,
                          2,
                          static_cast<uint32_t>(matmulTiling.baseM),
                          static_cast<uint32_t>(matmulTiling.baseN),
                          static_cast<uint32_t>(matmulTiling.baseK),
                          static_cast<uint32_t>(matmulTiling.isBias),
                          1,
                          tilingData.shiftValue};

    Params p = {{static_cast<int64_t>(matmulTiling.M), static_cast<int64_t>(matmulTiling.N),
                 static_cast<int64_t>(matmulTiling.Ka), static_cast<int64_t>(params.batchC)},
                {x, weight, y, bias, nullptr, antiquantScale},
                {static_cast<int64_t>(matmulTiling.baseM), static_cast<int64_t>(matmulTiling.baseN),
                 static_cast<int64_t>(tilingData.mTailTile), static_cast<int64_t>(tilingData.nTailTile),
                 1, 1, 0, 0},
                qbmmParams};

    MatmulKernel qbmm;
    qbmm(p);
}
} // namespace WeightQuantBatchMatmulV2::Arch35
