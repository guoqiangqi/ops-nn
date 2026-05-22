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
 * \file sync_batch_norm_gather_stats_with_counts_apt.cpp
 * \brief SyncBatchNormGatherStatsWithCounts kernel 入口（APT entry）
 *
 * 入参顺序遵循 REG_OP（op_graph/sync_batch_norm_gather_stats_with_counts_proto.h）：
 *   mean_all, invert_std_all, count_all, mean_broadcast, count_sum, running_var,
 *   invert_std, running_var_update, workspace, tiling
 *
 * TilingKey 仅 1 个 bool isTailR：
 *   isTailR=0 → ARA (C ≥ 2, tail A)
 *   isTailR=1 → AR  (C = 1, tail R)
 *
 * dtype 由框架按首个输入 mean_all 命名为 DTYPE_MEAN_ALL，
 * 自动按 REG_OP 声明的 dtype 列表（fp16 / bf16 / fp32）生成实例。
 */

#include "arch35/sync_batch_norm_gather_stats_with_counts.h"

// APT 模板入口：模板参数从 TilingKey bool 展开
template <bool isTailR>
__global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_broadcast,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std, GM_ADDR running_var_update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsWithCountsTilingData,
                                tilingData, tiling);

    NsSyncBatchNormGatherStatsWithCounts::SyncBatchNormGatherStatsWithCounts<DTYPE_MEAN_ALL, isTailR> op;
    op.Init(mean_all, invert_std_all, count_all, mean_broadcast,
            count_sum, running_var, invert_std, running_var_update,
            &tilingData);
    op.Process();
    (void)workspace;  // workspace 不使用（normal 模板 SetWorkspaceSize(0)）
}
