/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file tanh_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/tanh_grad_tiling_data.h"
#include "../op_kernel/tanh_grad_tiling_key.h"
#include <cmath>
#include <algorithm>

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t BLOCK_SIZE = 32U;
constexpr uint32_t MAX_TILE_NUM = 256U;
constexpr uint32_t MIN_TILE_LENGTH = 16U;
constexpr uint32_t MAX_TILE_LENGTH = 1024U;
constexpr uint32_t VECTOR_OPS_PER_CYCLE = 256U;
constexpr uint32_t HBM_BW_BYTES_PER_CYCLE = 32U;
constexpr uint32_t GM_TRANSFER_GRANULARITY = 512U;
constexpr uint32_t MIN_TRANSFER_FOR_PEAK_BW = 16384U;
constexpr uint32_t BUFFER_NUM = 2U;

struct TanhGradCompileInfo {};

struct TilingConfig {
    uint32_t tileDataNum;
    uint32_t coreNum;
    double cost;
};

// TilingSolver cost model for vector operators (ported from tiling_solver_zjh)
// Evaluates: MTE2 transfer time, Vector compute time, pipeline overlap, multi-core efficiency
static double evaluate_cost(uint32_t tile_length, uint32_t tile_num,
                            uint32_t block_dim, uint32_t dtype_size,
                            uint32_t total_length, uint32_t num_queues) {
    uint32_t gran = GM_TRANSFER_GRANULARITY;
    uint32_t aligned_tl = ((tile_length * dtype_size + gran - 1) / gran) * gran;
    double align_ratio = (double)aligned_tl / std::max((uint32_t)tile_length * dtype_size, (uint32_t)1);

    uint32_t mte2_bytes_per_tile = tile_length * dtype_size * num_queues;
    double mte2_time_per_tile = (double)mte2_bytes_per_tile * align_ratio / HBM_BW_BYTES_PER_CYCLE;
    double total_mte2_time = tile_num * mte2_time_per_tile;

    double s_vector = (double)HBM_BW_BYTES_PER_CYCLE / (VECTOR_OPS_PER_CYCLE * dtype_size);
    double vector_time_per_tile = tile_length * s_vector;
    double total_vector_time = tile_num * vector_time_per_tile;

    double total_cost = std::max(total_mte2_time, total_vector_time);

    // Multi-core parallelism
    double parallel_efficiency = 1.0;
    if (block_dim > 1) {
        uint32_t tiles_per_block = tile_num * tile_length;
        uint32_t full_blocks = total_length / tiles_per_block;
        uint32_t tail_elements = total_length - full_blocks * tiles_per_block;
        bool has_tail = (tail_elements > 0);

        if (has_tail) {
            double avg_load = (double)total_length / block_dim;
            double max_load = (double)tiles_per_block;
            double load_imbalance = (max_load - avg_load) / avg_load;
            parallel_efficiency = 1.0 / (1.0 + load_imbalance);
        }

        double comm_overhead = 0.05 * std::log2((double)block_dim);
        parallel_efficiency *= (1.0 - comm_overhead);
        parallel_efficiency = std::max(parallel_efficiency, 0.4);

        total_cost = total_cost / (block_dim * parallel_efficiency);

        double sync_overhead = block_dim * tile_num * 10 * s_vector;
        total_cost += sync_overhead;
    }

    if (tile_length * dtype_size < MIN_TRANSFER_FOR_PEAK_BW) {
        total_cost *= 2.0;
    }

    return total_cost;
}

static TilingConfig solve_tiling_optimal(uint32_t total_elements, uint32_t dtype_size,
                                          uint32_t ub_size, uint32_t max_cores,
                                          uint32_t num_queues) {
    TilingConfig best;
    best.cost = 1e30;
    best.tileDataNum = 32;
    best.coreNum = 1;

    for (uint32_t tn = 1; tn <= MAX_TILE_NUM; tn++) {
        for (uint32_t tl = MIN_TILE_LENGTH; tl <= MAX_TILE_LENGTH; tl += 16) {
            if ((tl * dtype_size) % BLOCK_SIZE != 0) continue;

            uint32_t ub_used = num_queues * BUFFER_NUM * tl * dtype_size;
            if (ub_used > ub_size) continue;

            uint32_t tiles_per_block = tn * tl;
            uint32_t bd = (total_elements + tiles_per_block - 1) / tiles_per_block;
            if (bd > max_cores) continue;

            double cost = evaluate_cost(tl, tn, bd, dtype_size, total_elements, num_queues);

            if (cost < best.cost) {
                best.cost = cost;
                best.tileDataNum = tl;
                best.coreNum = bd;
            }
        }
    }

    return best;
}

static ge::graphStatus TilingParseForTanhGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetPlatformInfo() == nullptr, OP_LOGE(context, "GetPlatformInfo is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TanhGradTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2、获取shape、属性信息
    OP_CHECK_IF(context->GetInputShape(0) == nullptr, OP_LOGE(context, "GetInputShape is nullptr"), return ge::GRAPH_FAILED);
    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t inputBytes = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), inputBytes);
    if (inputNum == 0 || inputBytes == 0) {
        OP_LOGE(context, "inputNum or inputBytes is 0");
        return ge::GRAPH_FAILED;
    }
    uint64_t inputLength = inputNum * inputBytes;

    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、cost-model tiling solver: 3 data queues + 2 temp float buffers = 5 queues for 16-bit types
    // For 32-bit types: only 3 data queues (no temp buffers needed)
    // Uniformly use 5 queues for UB capacity check (worst-case safe)
    uint32_t num_queues = 5;
    TilingConfig optimal = solve_tiling_optimal(static_cast<uint32_t>(inputNum), inputBytes,
                                                 static_cast<uint32_t>(ubSize), static_cast<uint32_t>(coreNum),
                                                 num_queues);

    uint32_t tileDataNum = optimal.tileDataNum;
    if (tileDataNum < MIN_TILE_LENGTH) tileDataNum = MIN_TILE_LENGTH;
    coreNum = optimal.coreNum;
    if (coreNum < 1) coreNum = 1;

    uint32_t tileBlockNum = (tileDataNum * inputBytes) / BLOCK_SIZE;
    if (tileBlockNum == 0) tileBlockNum = 1;

    uint64_t inputLengthAlgin = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    uint32_t totalAlignedBlocks = inputLengthAlgin / BLOCK_SIZE;
    if (static_cast<uint32_t>(coreNum) > totalAlignedBlocks) {
        coreNum = totalAlignedBlocks;
    }

    // 5、计算coreNum
    if (tileDataNum >= inputNum) {
        coreNum = 1;
    } else {
        coreNum = (static_cast<uint64_t>(coreNum) < inputLengthAlgin / BLOCK_SIZE) ? coreNum :
                                                                                      inputLengthAlgin / BLOCK_SIZE;
    }

    // 6、计算每个core处理的数据块数
    uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE / coreNum;
    uint64_t tailBlockNum = (inputLengthAlgin / BLOCK_SIZE) % coreNum;

    uint64_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    uint64_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    uint64_t bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    uint64_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    // 7、设置tiling信息
    TanhGradTilingData* tiling = context->GetTilingData<TanhGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(TanhGradTilingData), 0, sizeof(TanhGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = tailBlockNum;

    context->SetBlockDim(coreNum);
    auto dataType = context->GetInputDesc(0)->GetDataType();
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), 0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(TanhGrad).Tiling(TanhGradTilingFunc).TilingParse<TanhGradCompileInfo>(TilingParseForTanhGrad);
} // namespace optiling
