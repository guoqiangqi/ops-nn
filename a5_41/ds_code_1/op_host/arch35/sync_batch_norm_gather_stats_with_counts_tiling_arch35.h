/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.h
 * \brief SyncBatchNormGatherStatsWithCounts tiling strategy header for arch35
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_

namespace optiling {

// 编译期信息（本算子无需静态编译信息）
struct SyncBatchNormGatherStatsWithCountsCompileInfo {
};

}  // namespace optiling

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_
