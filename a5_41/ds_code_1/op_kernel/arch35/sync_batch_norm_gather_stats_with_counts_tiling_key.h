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
 * \file sync_batch_norm_gather_stats_with_counts_tiling_key.h
 * \brief SyncBatchNormGatherStatsWithCounts tiling key declare
 */

#ifndef __SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H__
#define __SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    SyncBatchNormGatherStatsWithCounts,
    // 是否group, 0表示normal模板, 1表示group模板
    ASCENDC_TPL_BOOL_DECL(isGroup, 0, 1),
    // 是否RA, 1表示RA, 0表示R
    ASCENDC_TPL_BOOL_DECL(isRA, 0, 1), );

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        // 是否group
        ASCENDC_TPL_BOOL_SEL(isGroup, 0, 1),
        // 是否RA
        ASCENDC_TPL_BOOL_SEL(isRA, 0, 1), ), );

#endif  // __SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H__
