/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_grad_tiling.cpp
 * \brief LayerNormGrad算子的tiling(分块)策略实现，支持成本模型驱动的多核切分、列分块模式和三种数据类型
 */

#include <algorithm>
#include <cmath>
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/layer_norm_grad_tiling_data.h"
#include "../op_kernel/layer_norm_grad_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t MAX_TILE_NUM = 256;
constexpr uint32_t MIN_TILE_LENGTH = 16;
constexpr uint32_t MAX_TILE_LENGTH = 4096;
constexpr uint32_t VECTOR_OPS_PER_CYCLE = 256;
constexpr uint32_t HBM_BW_BYTES_PER_CYCLE = 32;
constexpr uint32_t GM_TRANSFER_GRANULARITY = 512;
constexpr uint32_t MIN_TRANSFER_FOR_PEAK_BW = 16384;

static const gert::Shape g_vec_1_shape = {1};

struct LayerNormGradCompileInfo {
};

struct RowTilingConfig {
    uint64_t rowsPerCore;
    uint64_t tailCoreRows;
    uint64_t usedCoreNum;
    uint32_t bufferNum;
    double   cost;
};

static double evaluate_row_cost(uint64_t rows_per_core, uint64_t tail_rows,
                                uint64_t core_num, uint32_t buf_num,
                                uint64_t D_padded, uint32_t dtype_size,
                                uint64_t total_N, uint32_t num_queues) {
    uint32_t tile_length = static_cast<uint32_t>(D_padded);
    uint32_t tile_num    = static_cast<uint32_t>(rows_per_core);

    if (tile_num == 0 || tile_length == 0) return 1e30;

    uint32_t gran = GM_TRANSFER_GRANULARITY;
    uint32_t aligned_tl = ((tile_length * dtype_size + gran - 1) / gran) * gran;
    double align_ratio = (double)aligned_tl / std::max((uint32_t)(tile_length * dtype_size), 1u);

    uint32_t mte2_bytes_per_row = tile_length * dtype_size * 3;
    double mte2_time_per_row = (double)mte2_bytes_per_row * align_ratio / HBM_BW_BYTES_PER_CYCLE;
    double total_mte2_time = tile_num * mte2_time_per_row;

    double s_vector = (double)HBM_BW_BYTES_PER_CYCLE / (VECTOR_OPS_PER_CYCLE * dtype_size);
    double vector_time_per_row = tile_length * s_vector * 10.0;
    double total_vector_time = tile_num * vector_time_per_row;

    double total_cost;
    if (buf_num >= 2) {
        total_cost = std::max(total_mte2_time, total_vector_time);
    } else {
        total_cost = total_mte2_time + total_vector_time;
    }

    if (core_num > 1) {
        double avg_load = (double)total_N / core_num;
        double max_load = (double)(rows_per_core + (tail_rows > 0 ? 1 : 0));
        double load_imbalance = (max_load - avg_load) / std::max(avg_load, 1.0);
        double parallel_efficiency = 1.0 / (1.0 + load_imbalance);

        double comm_overhead = 0.05 * std::log2((double)core_num);
        parallel_efficiency *= (1.0 - comm_overhead);
        parallel_efficiency = std::max(parallel_efficiency, 0.4);

        total_cost = total_cost / (core_num * parallel_efficiency);

        double sync_overhead = core_num * tile_num * 10 * s_vector;
        total_cost += sync_overhead;
    }

    if (tile_length * dtype_size < MIN_TRANSFER_FOR_PEAK_BW) {
        total_cost *= 2.0;
    }
    if (buf_num == 1) {
        total_cost += 100.0;
    }

    return total_cost;
}

static RowTilingConfig solve_row_tiling_optimal(uint64_t N, uint64_t D_padded,
                                                 uint32_t dtype_size, uint64_t ub_size,
                                                 uint32_t max_cores, uint32_t num_queues) {
    RowTilingConfig best;
    best.cost = 1e30;
    best.rowsPerCore = N;
    best.tailCoreRows = 0;
    best.usedCoreNum = 1;
    best.bufferNum = 2;

    uint32_t max_core_search = std::min(static_cast<uint32_t>(max_cores), static_cast<uint32_t>(N));
    for (uint32_t cn = 1; cn <= max_core_search; ++cn) {
        uint64_t rpc = N / cn;
        uint64_t tail = N % cn;

        for (uint32_t bn = 1; bn <= 2; ++bn) {
            uint64_t max_rows_in_core = rpc + (tail > 0 ? 1 : 0);
            if (max_rows_in_core == 0) max_rows_in_core = 1;

            uint32_t calc_dtype_size = (dtype_size == 2) ? 4 : dtype_size;
            uint64_t queue_ub = 3ULL * bn * D_padded * dtype_size;
            uint64_t calc_ub  = 8ULL * D_padded * calc_dtype_size;
            uint64_t elem_per_repeat = 256u / calc_dtype_size;
            uint64_t elem_per_block  = 32u / calc_dtype_size;
            uint64_t first_repeats   = (D_padded + elem_per_repeat - 1) / elem_per_repeat;
            uint64_t aligned_repeats = ((first_repeats + elem_per_block - 1) / elem_per_block) * elem_per_block;
            uint64_t reduce_ub = aligned_repeats * elem_per_block * calc_dtype_size;

            uint64_t total_ub = queue_ub + calc_ub + reduce_ub;
            if (total_ub > ub_size) continue;

            double cost = evaluate_row_cost(rpc, tail, cn, bn,
                                            D_padded, dtype_size, N, num_queues);

            if (cost < best.cost) {
                best.cost = cost;
                best.rowsPerCore = rpc;
                best.tailCoreRows = tail;
                best.usedCoreNum = cn;
                best.bufferNum = bn;
            }
        }
    }

    return best;
}

static RowTilingConfig make_balanced_row_tiling(uint64_t N, uint32_t max_cores, uint32_t buffer_num)
{
    RowTilingConfig config;
    config.usedCoreNum = std::min<uint64_t>(N, static_cast<uint64_t>(max_cores));
    if (config.usedCoreNum == 0) {
        config.usedCoreNum = 1;
    }
    config.rowsPerCore = N / config.usedCoreNum;
    config.tailCoreRows = N % config.usedCoreNum;
    config.bufferNum = buffer_num;
    config.cost = 0.0;
    return config;
}

static uint64_t CeilAlign(uint64_t value, uint64_t align)
{
    return ((value + align - 1U) / align) * align;
}

static uint64_t CalcReduceUb(uint64_t elemCount, uint64_t elemBytes)
{
    const uint64_t elemPerRepeat = 256u / elemBytes;
    const uint64_t elemPerBlock = 32u / elemBytes;
    const uint64_t firstRepeats = (elemCount + elemPerRepeat - 1u) / elemPerRepeat;
    const uint64_t alignedRepeats = ((firstRepeats + elemPerBlock - 1u) / elemPerBlock) * elemPerBlock;
    return alignedRepeats * elemPerBlock * elemBytes;
}

static uint64_t CalcWholeRowUb(uint64_t dPadded, uint32_t dtypeSize)
{
    const uint32_t calcDtypeSize = (dtypeSize == 2) ? 4 : dtypeSize;
    const uint64_t queueUb = 3ULL * dPadded * dtypeSize;
    const uint64_t calcUb = 8ULL * dPadded * calcDtypeSize;
    const uint64_t reduceUb = CalcReduceUb(dPadded, calcDtypeSize);
    return queueUb + calcUb + reduceUb;
}

static uint64_t CalcColSplitUb(uint64_t tileColsAligned, uint32_t dtypeSize,
                               bool needFloatConvert, uint64_t maxCoreRows)
{
    const uint64_t accumBytes = sizeof(float);
    const uint64_t queueUb = 4ULL * tileColsAligned * dtypeSize;
    const uint64_t gammaUb = tileColsAligned * accumBytes;
    const uint64_t xhatUb = tileColsAligned * accumBytes;
    const uint64_t dxhatUb = tileColsAligned * accumBytes;
    const uint64_t tmpUb = tileColsAligned * accumBytes;
    const uint64_t tileGradUb = 2ULL * tileColsAligned * accumBytes;
    const uint64_t rowScalarUb = 2ULL * maxCoreRows * accumBytes;
    const uint64_t reduceUb = CalcReduceUb(tileColsAligned, accumBytes);
    const uint64_t castScratchUb = needFloatConvert ? 2ULL * tileColsAligned * dtypeSize : 0ULL;
    return queueUb + gammaUb + xhatUb + dxhatUb + tmpUb + tileGradUb + rowScalarUb + reduceUb + castScratchUb;
}

static uint64_t SearchTileCols(uint64_t D, uint32_t dtypeSize, bool needFloatConvert,
                               uint64_t ubLength, uint64_t maxCoreRows)
{
    constexpr uint64_t kColSplitUbSafetyBytes = 2048;
    if (ubLength <= kColSplitUbSafetyBytes) {
        return 0;
    }
    const uint64_t effectiveUbLength = ubLength - kColSplitUbSafetyBytes;
    const uint64_t alignElems = 32u / dtypeSize;
    uint64_t lo = std::min(alignElems, D);
    uint64_t hi = D;
    uint64_t best = 0;
    while (lo <= hi) {
        uint64_t mid = lo + (hi - lo) / 2u;
        mid = (mid / alignElems) * alignElems;
        if (mid == 0) {
            mid = alignElems;
        }
        if (mid > D) {
            mid = (D / alignElems) * alignElems;
        }
        if (mid == 0) {
            break;
        }
        const uint64_t alignedMid = CeilAlign(mid, alignElems);
        if (CalcColSplitUb(alignedMid, dtypeSize, needFloatConvert, maxCoreRows) <= effectiveUbLength) {
            best = mid;
            lo = mid + alignElems;
        } else {
            if (mid <= alignElems) {
                break;
            }
            hi = mid - alignElems;
        }
    }
    return best;
}

static int64_t GetTypeSize(ge::DataType dtype) {
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return 2;
    }
    return 4;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LayerNormGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 获取输入形状 dy: [N, D]
    auto dyShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);
    auto inputShapeDy = dyShape->GetStorageShape();
    if (inputShapeDy.GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    uint64_t N = static_cast<uint64_t>(inputShapeDy.GetDim(0));
    uint64_t D = static_cast<uint64_t>(inputShapeDy.GetDim(1));

    if (N == 0 || D == 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }

    uint32_t dataTypeLength = 0;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        dataTypeLength = 2;
    } else {
        dataTypeLength = 4;
    }

    // 32字节对齐
    uint64_t alignElems = 32u / dataTypeLength;
    uint64_t DPadded = ((D + alignElems - 1u) / alignElems) * alignElems;
    bool needFloatConvert = (dataTypeLength == 2);

    // 获取tiling数据
    LayerNormGradTilingData* tiling = context->GetTilingData<LayerNormGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(LayerNormGradTilingData), 0, sizeof(LayerNormGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // ---- 成本模型驱动的多核行分片 ----
    uint32_t num_queues = needFloatConvert ? 11 : 8;

    RowTilingConfig optimal = solve_row_tiling_optimal(N, DPadded, dataTypeLength,
                                                       ubSize, coreNum, num_queues);

    if (optimal.cost >= 1e29 || optimal.usedCoreNum == 0) {
        optimal.rowsPerCore = N;
        optimal.tailCoreRows = 0;
        optimal.usedCoreNum = 1;
        optimal.bufferNum = 1;
        optimal.cost = evaluate_row_cost(N, 0, 1, 1, DPadded, dataTypeLength, N, num_queues);
    }

    uint64_t usedCoreNum  = optimal.usedCoreNum;
    uint64_t rowsPerCore  = optimal.rowsPerCore;
    uint64_t tailCoreRows = optimal.tailCoreRows;
    uint32_t BUFFER_NUM   = optimal.bufferNum;
    uint64_t maxCoreRows  = rowsPerCore + (tailCoreRows > 0 ? 1ULL : 0ULL);
    if (maxCoreRows == 0) {
        maxCoreRows = 1;
    }

    uint32_t colSplitMode = 0;
    uint64_t tileCols = D;
    uint64_t tileColsAligned = DPadded;

    // ---- 检查是否需要列分块模式 ----
    const uint64_t wholeRowRequiredUb = CalcWholeRowUb(DPadded, dataTypeLength);
    if (wholeRowRequiredUb > ubSize) {
        colSplitMode = 1;
        RowTilingConfig colSplitConfig = make_balanced_row_tiling(N, coreNum, 1);
        usedCoreNum = colSplitConfig.usedCoreNum;
        rowsPerCore = colSplitConfig.rowsPerCore;
        tailCoreRows = colSplitConfig.tailCoreRows;
        BUFFER_NUM = colSplitConfig.bufferNum;
        maxCoreRows = rowsPerCore + (tailCoreRows > 0 ? 1ULL : 0ULL);
        if (maxCoreRows == 0) {
            maxCoreRows = 1;
        }
        tileCols = SearchTileCols(D, dataTypeLength, needFloatConvert, ubSize, maxCoreRows);
        if (tileCols == 0) {
            OP_LOGE(context, "no valid tileCols for ubSize=%lu D=%lu dtypeBytes=%u maxCoreRows=%lu",
                    ubSize, D, dataTypeLength, maxCoreRows);
            return ge::GRAPH_FAILED;
        }
        tileColsAligned = CeilAlign(tileCols, alignElems);
    }

    uint64_t numColTiles = (D + tileCols - 1u) / tileCols;
    uint64_t workspaceTileStride = CeilAlign(tileColsAligned, static_cast<uint64_t>(64u / sizeof(float)));

    // ---- 填写 tiling 数据 ----
    tiling->N = N;
    tiling->D = D;
    tiling->DPadded = DPadded;
    tiling->rowsPerCore = rowsPerCore;
    tiling->tailCoreRows = tailCoreRows;
    tiling->usedCoreNum = usedCoreNum;
    tiling->bufferNum = BUFFER_NUM;
    tiling->needFloatConvert = needFloatConvert ? 1 : 0;
    tiling->colSplitMode = colSplitMode;
    tiling->tileCols = tileCols;
    tiling->tileColsAligned = tileColsAligned;
    tiling->numColTiles = numColTiles;
    tiling->workspaceTileStride = workspaceTileStride;
    tiling->maxCoreRows = maxCoreRows;

    context->SetBlockDim(static_cast<int32_t>(usedCoreNum));

    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // ---- workspace 分配 ----
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto sysWsSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (usedCoreNum > 1) {
        if (colSplitMode == 0) {
            uint64_t wsOffset = CeilAlign(DPadded, static_cast<uint64_t>(64 / sizeof(float)));
            currentWorkspace[0] = static_cast<size_t>(usedCoreNum) * 2ULL * wsOffset * sizeof(float) + sysWsSize;
        } else {
            currentWorkspace[0] = static_cast<size_t>(usedCoreNum) * numColTiles *
                                  2ULL * workspaceTileStride * sizeof(float) + sysWsSize;
        }
    } else {
        currentWorkspace[0] = sysWsSize;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLayerNormGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LayerNormGrad).Tiling(LayerNormGradTilingFunc).TilingParse<LayerNormGradCompileInfo>(TilingParseForLayerNormGrad);
} // namespace optiling
