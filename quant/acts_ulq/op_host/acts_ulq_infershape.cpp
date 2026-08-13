/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include <vector>

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4InIdxAndOutVector(gert::InferShapeContext* context, int64_t input_idx,
                                                    const std::vector<int64_t>& output_idxs)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_shape);
    for (int64_t idx : output_idxs) {
        auto out_shape = context->GetOutputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
        *out_shape = *in_shape;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ActsULQ(gert::InferShapeContext* context)
{
    const int64_t clamp_min_idx = 1;
    const int64_t clamp_max_idx = 2;
    auto clamp_min_shape = context->GetInputShape(clamp_min_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, clamp_min_shape);
    OP_CHECK_IF(clamp_min_shape->GetShapeSize() != 1, OP_LOGE(context, "ActsULQ: The size of clamp_min must be 1!"),
                return ge::GRAPH_FAILED);
    auto clamp_max_shape = context->GetInputShape(clamp_max_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, clamp_max_shape);
    OP_CHECK_IF(clamp_max_shape->GetShapeSize() != 1, OP_LOGE(context, "ActsULQ: The size of clamp_max must be 1!"),
                return ge::GRAPH_FAILED);

    static const std::vector<int64_t> output_idx_list{0, 1, 2, 3};
    return InferShape4InIdxAndOutVector(context, 0, output_idx_list);
}

IMPL_OP_INFERSHAPE(ActsULQ).InferShape(InferShape4ActsULQ);

} // namespace ops
