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
 * \file sync_batch_norm_gather_stats_with_counts_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

constexpr size_t INDEX_RUNNINGVAR = 5;
constexpr size_t INDEX_INVERTSTD = 0;
constexpr size_t INDEX_RUNNINGVARUPDATA = 1;

namespace ops {

static ge::graphStatus SyncBatchNormGatherStatsWithCountsInferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape* x5_shape = context->GetInputShape(INDEX_RUNNINGVAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, x5_shape);

    gert::Shape *output_shape_1 = context->GetOutputShape(INDEX_INVERTSTD);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_1);
    gert::Shape *output_shape_2 = context->GetOutputShape(INDEX_RUNNINGVARUPDATA);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_2);

    *output_shape_1 = *x5_shape;
    *output_shape_2 = *x5_shape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStatsWithCounts).InferShape(SyncBatchNormGatherStatsWithCountsInferShapeFunc);
} // namespace ops
