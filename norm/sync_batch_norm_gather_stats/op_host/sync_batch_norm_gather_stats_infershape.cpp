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
 * \file sync_batch_norm_gather_stats_infershape.cpp
 * \brief
 */
#include <vector>
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t SYNC_IDX_IN_RN_MEAN = 3;
static constexpr size_t SYNC_IDX_OUT_BT_MEAN = 0;
static constexpr size_t SYNC_IDX_OUT_BT_STD = 1;
static constexpr size_t SYNC_IDX_OUT_UP_MEAN = 2;
static constexpr size_t SYNC_IDX_OUT_UP_VAR = 3;

static ge::graphStatus SyncBatchNormGatherStatsInferShape(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do SyncBatchNormGatherStatsInferShape");

    const gert::Shape* rn_mean_shape = context->GetInputShape(SYNC_IDX_IN_RN_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context, rn_mean_shape);

    const std::vector<int64_t> out_idxs{SYNC_IDX_OUT_BT_MEAN, SYNC_IDX_OUT_BT_STD, SYNC_IDX_OUT_UP_MEAN,
                                        SYNC_IDX_OUT_UP_VAR};
    for (int64_t idx : out_idxs) {
        gert::Shape* out_shape = context->GetOutputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
        *out_shape = *rn_mean_shape;
    }

    OP_LOGD(context->GetNodeName(), "End to do SyncBatchNormGatherStatsInferShape");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats).InferShape(SyncBatchNormGatherStatsInferShape);
} // namespace ops
