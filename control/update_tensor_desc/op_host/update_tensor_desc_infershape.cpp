/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file update_tensor_desc_infershape.cpp
 * \brief UpdateTensorDesc 形状推导：y.shape = tuple(attr shape)（覆写式强制，
 *   x 为占位输入不参与推导）。dtype 推导（y 恒 DT_INT64）在
 *   op_graph/update_tensor_desc_graph_infer.cpp 注册。
 *   早校验（fail-fast）：rank(attr shape) ∈ [1, kMaxDimNum]，每元素非负 int64，
 *   numel(attr shape) ≥ kDescSize（连乘溢出拒绝）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "utils/extern_math_util.h"
#include "../op_kernel/arch35/update_tensor_desc_tiling_data.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4UpdateTensorDesc(gert::InferShapeContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::TypedContinuousVector<int64_t>* shapeVec = attrs->GetListInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeVec);

    const char* nodeName = context->GetNodeName();

    const int64_t rank = static_cast<int64_t>(shapeVec->GetSize());
    if (rank < 1 || rank > kMaxDimNum) {
        OP_LOGE(nodeName, "rank(attr shape)=%ld out of range [1, %ld]", rank, kMaxDimNum);
        return ge::GRAPH_FAILED;
    }
    const int64_t* dims = shapeVec->GetData();
    int64_t numel = 1;
    for (int64_t i = 0; i < rank; i++) {
        if (dims[i] < 0) {
            OP_LOGE(nodeName, "attr shape[%ld]=%ld is negative", i, dims[i]);
            return ge::GRAPH_FAILED;
        }
        int64_t next = 0;
        if (ge::MulOverflow(numel, dims[i], next)) {
            OP_LOGE(nodeName, "numel(attr shape) multiplication overflow at dim[%ld], numel=%ld, dim=%ld", i, numel,
                    dims[i]);
            return ge::GRAPH_FAILED;
        }
        numel = next;
    }
    if (numel < kDescSize) {
        OP_LOGE(nodeName, "numel(attr shape)=%ld below %ld", numel, kDescSize);
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    yShape->SetDimNum(0);
    for (int64_t i = 0; i < rank; i++) {
        yShape->AppendDim(dims[i]);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(UpdateTensorDesc).InferShape(InferShape4UpdateTensorDesc);

} // namespace ops
