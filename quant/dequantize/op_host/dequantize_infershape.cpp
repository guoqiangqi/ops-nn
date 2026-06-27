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

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4Dequantize(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    const gert::Shape* min_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, min_shape);
    const gert::Shape* max_shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, max_shape);

    if (min_shape->GetDimNum() != max_shape->GetDimNum()) {
        OP_LOGE(context, "min_range and max_range shape mismatch: rank %zu vs %zu",
                min_shape->GetDimNum(), max_shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < min_shape->GetDimNum(); ++i) {
        if (min_shape->GetDim(i) != max_shape->GetDim(i)) {
            OP_LOGE(context, "min_range and max_range dim %zu mismatch: %ld vs %ld",
                    i, min_shape->GetDim(i), max_shape->GetDim(i));
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    int64_t xRank = (int64_t)x_shape->GetDimNum();
    int64_t rRank = (int64_t)min_shape->GetDimNum();
    int64_t maxRank = std::max(xRank, rRank);

    std::vector<int64_t> xDims, rDims;
    for (int64_t i = 0; i < xRank; i++) xDims.push_back(x_shape->GetDim(i));
    for (int64_t i = 0; i < rRank; i++) rDims.push_back(min_shape->GetDim(i));

    std::vector<int64_t> outDims;
    for (int64_t d = 0; d < maxRank; d++) {
        int64_t xDim = (d < maxRank - xRank) ? 1 : xDims[d - (maxRank - xRank)];
        int64_t rDim = (d < maxRank - rRank) ? 1 : rDims[d - (maxRank - rRank)];
        if (xDim == rDim) {
            outDims.push_back(xDim);
        } else if (xDim == 1) {
            outDims.push_back(rDim);
        } else if (rDim == 1) {
            outDims.push_back(xDim);
        } else {
            OP_LOGE(context, "Broadcast shape mismatch at dim %ld: x=%ld, range=%ld",
                    d, xDim, rDim);
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape outShape;
    for (auto d : outDims) outShape.AppendDim(d);
    *output_shape = outShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Dequantize).InferShape(InferShape4Dequantize);

} // namespace ops
