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
 * \file add_row_ranges_regbase_kahan_tiling.h
 * \brief Ascend950 (DAV_3510) RegBase Kahan tiling for add_row_ranges operator
 *
 * 方案 arr-regvec-kahan-v2 的 host 侧：
 *   - numLaneGroups = 2 当且仅当 M*ceil(N/128) >= coreNum/2，否则 1；
 *     tileCols = numLaneGroups * 64（每 lane 组一个 64-fp32-lane VL）；
 *   - tasks = M * ceil(N / tileCols)，usedCoreNum = min(coreNum, tasks)，
 *     不使用每核最小元素门限压核；
 *   - TilingData 尾部追加 M/tileCols/numLaneGroups/numColTiles/usedCoreNum/blockRows，
 *     前三个字段 totalElements/N/K 的类型与顺序不变（fallback 只读这三项）；
 *   - TilingKey = ADD_ROW_RANGES_TPL_SCH_MODE_KAHAN（仅 Ascend950）。
 */

#ifndef ADD_ROW_RANGES_REGBASE_KAHAN_TILING_H_
#define ADD_ROW_RANGES_REGBASE_KAHAN_TILING_H_

#include <cstdint>

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_host/tiling_util.h"
#include "../../op_kernel/arch35/add_row_ranges_tiling_data.h"
#include "../../op_kernel/arch35/add_row_ranges_tiling_key.h"

namespace optiling {

constexpr int64_t KAHAN_LANES_PER_GROUP = 64;
constexpr int64_t KAHAN_BLOCK_ROWS = 16;
constexpr uint32_t KAHAN_DCACHE_SIZE = 128 * 1024;
constexpr uint32_t KAHAN_STATIC_UB_ESTIMATE = 0;

inline ge::graphStatus AddRowRangesKahanTiling(gert::TilingContext* context, int64_t M, int64_t N, int64_t K,
                                               uint64_t ubSize, int64_t coreNum)
{
    const int64_t totalElements = M * N;
    OP_CHECK_IF(totalElements > static_cast<int64_t>(INT32_MAX),
                OP_LOGE(context, "totalElements %ld exceeds INT32_MAX, not supported", totalElements),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(M > static_cast<int64_t>(INT32_MAX), OP_LOGE(context, "M %ld exceeds INT32_MAX", M),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(N > static_cast<int64_t>(INT32_MAX), OP_LOGE(context, "N %ld exceeds INT32_MAX", N),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(K > static_cast<int64_t>(INT32_MAX), OP_LOGE(context, "K %ld exceeds INT32_MAX", K),
                return ge::GRAPH_FAILED);

    const int64_t wideTasks = M * Ops::Base::CeilDiv(N, 2 * KAHAN_LANES_PER_GROUP);
    const int64_t groups = (wideTasks * 2 >= coreNum) ? 2 : 1;
    const int64_t tileCols = groups * KAHAN_LANES_PER_GROUP;
    const int64_t numColTiles = Ops::Base::CeilDiv(N, tileCols);
    const int64_t tasks = M * numColTiles;
    int64_t usedCoreNum = (tasks < coreNum) ? tasks : coreNum;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    AddRowRangesTilingData* tiling = context->GetTilingData<AddRowRangesTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(AddRowRangesTilingData), 0, sizeof(AddRowRangesTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->totalElements = totalElements;
    tiling->N = static_cast<int32_t>(N);
    tiling->K = static_cast<int32_t>(K);
    tiling->M = static_cast<int32_t>(M);
    tiling->tileCols = static_cast<int32_t>(tileCols);
    tiling->numLaneGroups = static_cast<int32_t>(groups);
    tiling->numColTiles = static_cast<int32_t>(numColTiles);
    tiling->usedCoreNum = static_cast<int32_t>(usedCoreNum);
    tiling->blockRows = static_cast<int32_t>(KAHAN_BLOCK_ROWS);

    context->SetBlockDim(static_cast<int32_t>(usedCoreNum));
    OP_CHECK_IF(ubSize <= KAHAN_DCACHE_SIZE + KAHAN_STATIC_UB_ESTIMATE,
                OP_LOGE(context, "ubSize %lu <= KAHAN_DCACHE_SIZE + KAHAN_STATIC_UB_ESTIMATE", ubSize),
                return ge::GRAPH_FAILED);
    auto res = context->SetLocalMemorySize(
        static_cast<uint32_t>(ubSize - KAHAN_DCACHE_SIZE - KAHAN_STATIC_UB_ESTIMATE));
    OP_CHECK_IF(res != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetLocalMemorySize failed, ubSize=%lu", ubSize),
                return ge::GRAPH_FAILED);

    uint64_t tilingKey = GET_TPL_TILING_KEY(ADD_ROW_RANGES_TPL_SCH_MODE_KAHAN);
    context->SetTilingKey(tilingKey);
    OP_LOGD(context,
            "AddRowRanges kahan route: soc=ASCEND950 M=%ld N=%ld K=%ld groups=%ld tileCols=%ld tasks=%ld "
            "usedCoreNum=%ld key=%lu",
            M, N, K, groups, tileCols, tasks, usedCoreNum, tilingKey);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif // ADD_ROW_RANGES_REGBASE_KAHAN_TILING_H_
