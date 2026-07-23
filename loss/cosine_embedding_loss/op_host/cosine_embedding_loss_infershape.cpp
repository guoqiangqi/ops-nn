/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {

// y = batch shape (all dims of x1 except the last / feature dim) for reduction "none";
// scalar for "sum"/"mean".  Rank-1 input [D] is a single sample -> batch shape is scalar.
static ge::graphStatus InferShapeCosineEmbeddingLoss(gert::InferShapeContext* context)
{
    auto x1_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1_shape);
    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* reduction = attrs->GetAttrPointer<char>(1); // index 1: margin(0), reduction(1)
    OP_CHECK_NULL_WITH_CONTEXT(context, reduction);

    if (strcmp(reduction, "none") == 0) {
        const size_t rank = x1_shape->GetDimNum();
        if (rank <= 1) {
            out_shape->SetDimNum(0); // 1-D input -> single sample -> scalar loss
        } else {
            out_shape->SetDimNum(rank - 1);
            for (size_t i = 0; i + 1 < rank; ++i) {
                out_shape->SetDim(i, x1_shape->GetDim(i));
            }
        }
    } else {
        out_shape->SetDimNum(0);
    }
    return GRAPH_SUCCESS;
}

// y is always fp32 (IR: .OUTPUT(y, DT_FLOAT)), regardless of x1/x2 dtype.
static ge::graphStatus InferDataTypeCosineEmbeddingLoss(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CosineEmbeddingLoss)
    .InferShape(InferShapeCosineEmbeddingLoss)
    .InferDataType(InferDataTypeCosineEmbeddingLoss);

} // namespace ops
