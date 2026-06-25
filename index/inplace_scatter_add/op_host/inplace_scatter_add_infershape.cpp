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
 * \file inplace_scatter_add_infershape.cpp
 * \brief Shape/Dtype inference for inplace_scatter_add
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_VAR = 0;
static constexpr int64_t IDX_INDICES = 1;
static constexpr int64_t IDX_UPDATES = 2;

static ge::graphStatus InferShapeInplaceScatterAdd(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeInplaceScatterAdd");

    // Get input shapes
    const gert::Shape* varShape = context->GetInputShape(IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    const gert::Shape* indicesShape = context->GetInputShape(IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    const gert::Shape* updatesShape = context->GetInputShape(IDX_UPDATES);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesShape);

    // Constraint: indices.ndim >= 1
    if (indicesShape->GetDimNum() < 1) {
        OP_LOGE(context->GetNodeName(), "indices must have at least 1 dimension");
        return ge::GRAPH_FAILED;
    }

    int64_t N = indicesShape->GetDim(0);
    size_t varDimNum = varShape->GetDimNum();

    if (indicesShape->GetDimNum() == 1) {
        // 1D indices: updates.shape == [N] + var.shape[1:]
        if (updatesShape->GetDimNum() != varDimNum) {
            OP_LOGE(context->GetNodeName(), "updates rank %zu != var rank %zu",
                updatesShape->GetDimNum(), varDimNum);
            return ge::GRAPH_FAILED;
        }
        if (updatesShape->GetDim(0) != N) {
            OP_LOGE(context->GetNodeName(), "updates.shape[0]=%ld != N=%ld",
                updatesShape->GetDim(0), N);
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 1; i < varDimNum; i++) {
            if (updatesShape->GetDim(i) != varShape->GetDim(i)) {
                OP_LOGE(context->GetNodeName(), "updates.shape[%zu]=%ld != var.shape[%zu]=%ld",
                    i, updatesShape->GetDim(i), i, varShape->GetDim(i));
                return ge::GRAPH_FAILED;
            }
        }
    } else {
        // Multi-dim indices: indices.shape == updates.shape
        if (indicesShape->GetDimNum() != updatesShape->GetDimNum()) {
            OP_LOGE(context->GetNodeName(), "indices rank %zu != updates rank %zu",
                indicesShape->GetDimNum(), updatesShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < indicesShape->GetDimNum(); i++) {
            if (indicesShape->GetDim(i) != updatesShape->GetDim(i)) {
                OP_LOGE(context->GetNodeName(), "indices.shape[%zu]=%ld != updates.shape[%zu]=%ld",
                    i, indicesShape->GetDim(i), i, updatesShape->GetDim(i));
                return ge::GRAPH_FAILED;
            }
        }
    }

    // Output shape = var shape (inplace)
    gert::Shape* outShape = context->GetOutputShape(IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    outShape->SetDimNum(varDimNum);
    for (size_t i = 0; i < varDimNum; i++) {
        outShape->SetDim(i, varShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End InferShapeInplaceScatterAdd");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InplaceScatterAdd).InferShape(InferShapeInplaceScatterAdd);
} // namespace ops
