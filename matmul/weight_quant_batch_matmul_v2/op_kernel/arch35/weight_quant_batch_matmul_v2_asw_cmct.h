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
 * \file weight_quant_batch_matmul_v2_asw_cmct.h
 * \brief WeightQuantBatchMatmulV2 ASW 场景的 cmct 装配层，对标 MatmulV3Advanced::MatMulActKernel：
 *        完成类型/布局/策略组装与 tiling 字段映射，驱动 WeightQuantBmmV2AswCubeKernel 执行。
 *        调度（ASW 滑窗 + 尾块再切分 + 4 维 batch 广播）复用 cmct QuantBatchMatmulV3Scheduler；
 *        计算使用 A16W8 专用的 BlockMmadA16W8FixpipeQuant（fixpipe 随路反量化）。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/epilogue/block_epilogue_empty.h"
#include "cmct/policy/dispatch_policy.h"
#include "cmct/utils/gemm_type.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/tuple_utils.h"
#include "../weight_quant_batch_matmul_v2_constant.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "block_mmad_a16w8_fixpipe_quant.h"
#include "weight_quant_batch_matmul_v2_asw_cube_kernel.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace Cmct::Gemm::QuantBatchMatmul;

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          QuantType antiQuantType>
__aicore__ inline void WeightQuantBmmV2AswCmctKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR bias,
                                                     GM_ADDR y, const void* tilingData)
{
    // L1/L0的TileShape由tiling动态决定
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 矩阵布局：C固定ND RowMajor
    using aLayout = AscendC::Std::conditional_t<aTrans, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = AscendC::Std::conditional_t<bTrans, layout::ColumnMajor, layout::RowMajor>;
    using cLayout = layout::RowMajor;

    // antiquantScale在该路径上已是fixpipe要求的uint64打包格式
    using X2ScaleType = uint64_t;

    using DispatchPolicy = MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, 0>;
    using BlockMmad = BlockMmadA16W8FixpipeQuant<DispatchPolicy, L1TileShape, L0TileShape, xType, aLayout, wType,
                                                 bLayout, yType, cLayout, biasType, cLayout, X2ScaleType>;
    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using BlockScheduler = QuantBatchMatmulV3Scheduler<>;
    using MatmulKernel = WeightQuantBmmV2AswCubeKernel<MatmulShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    const auto* tiling = static_cast<const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams*>(tilingData);
    const auto& mmTiling = tiling->matmulTiling;

    using WQBmmTiling = typename MatmulKernel::WQBmmTiling;
    WQBmmTiling wqParams{static_cast<uint32_t>(tiling->params.batchA1),
                         static_cast<uint32_t>(tiling->params.batchA2),
                         static_cast<uint32_t>(tiling->params.batchA3),
                         static_cast<uint32_t>(tiling->params.batchA4),
                         static_cast<uint32_t>(tiling->params.batchB1),
                         static_cast<uint32_t>(tiling->params.batchB2),
                         static_cast<uint32_t>(tiling->params.batchB3),
                         static_cast<uint32_t>(tiling->params.batchB4),
                         static_cast<uint32_t>(tiling->params.batchC1),
                         static_cast<uint32_t>(tiling->params.batchC2),
                         static_cast<uint32_t>(tiling->params.batchC3),
                         static_cast<uint32_t>(tiling->params.batchC4),
                         static_cast<uint32_t>(tiling->params.biasWithBatch),
                         antiQuantType == QuantType::PER_CHANNEL ?
                             static_cast<uint32_t>(QuantMode::PERCHANNEL_MODE) :
                             static_cast<uint32_t>(QuantMode::PERTENSOR_MODE),
                         static_cast<uint32_t>(mmTiling.stepKa * mmTiling.baseK),  // kAL1
                         static_cast<uint32_t>(mmTiling.stepKb * mmTiling.baseK),  // kBL1
                         2,                                                        // nBufferNum: A/B L1双buffer
                         static_cast<uint32_t>(mmTiling.baseM),
                         static_cast<uint32_t>(mmTiling.baseN),
                         static_cast<uint32_t>(mmTiling.baseK),
                         static_cast<uint32_t>(mmTiling.isBias),
                         static_cast<uint32_t>(mmTiling.dbL0C),
                         tiling->shiftValue,
                         static_cast<uint32_t>(tiling->l2CacheDisable)};

    using Params = typename MatmulKernel::Params;
    // mTailTile/nTailTile之外，尾块沿baseM/baseN的再切分（mBaseTailSplitCnt等）本场景不使用，固定为1
    Params params = {{mmTiling.M, mmTiling.N, mmTiling.Ka, static_cast<int64_t>(tiling->params.batchC)}, // m n k batch
                     {x, weight, y, bias, nullptr, antiquantScale},                                      // gm addr
                     {mmTiling.baseM, mmTiling.baseN, tiling->mTailTile, tiling->nTailTile, 1, 1, 0, 0},
                     wqParams};
    MatmulKernel mm;
    mm(params);
}
} // namespace WeightQuantBatchMatmulV2::Arch35
