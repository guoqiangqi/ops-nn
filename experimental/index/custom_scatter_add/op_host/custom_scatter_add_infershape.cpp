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
 * \file custom_scatter_add_infershape.cpp
 * \brief infer shape for custom_scatter_add
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;

namespace ops {

constexpr int32_t INDEX_INPUT_VAR = 0;
constexpr int32_t INDEX_INPUT_INDEX = 1;
constexpr int32_t INDEX_INPUT_SRC = 2;
constexpr int32_t INDEX_OUTPUT_VAR = 0;
constexpr int32_t INDEX_ATTR_DIM = 0;
constexpr int32_t MAX_VAR_RANK = 8;

static ge::graphStatus InferShapeCustomScatterAdd(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(INDEX_INPUT_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    const gert::Shape* idxShape = context->GetInputShape(INDEX_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShape);
    const gert::Shape* srcShape = context->GetInputShape(INDEX_INPUT_SRC);
    OP_CHECK_NULL_WITH_CONTEXT(context, srcShape);
    gert::Shape* varOutShape = context->GetOutputShape(INDEX_OUTPUT_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);

    // SE §6.4: var_out.shape == var.shape（inplace 输出 shape 等于 var shape）
    *varOutShape = *varShape;

    // ── 维度校验（MDE §3.2.1，与 tiling 侧同步；未知 rank/dim 时跳过）──
    if (Ops::Base::IsUnknownRank(*varShape)) {
        return ge::GRAPH_SUCCESS;
    }
    size_t varRank = varShape->GetDimNum();

    // 1. rank(var)==rank(index)==rank(src)，2. 1 <= rank <= 8
    OP_CHECK_IF(varRank < 1 || varRank > static_cast<size_t>(MAX_VAR_RANK),
        OP_LOGE(context, "var rank must be in [1, 8], got %zu", varRank),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(idxShape->GetDimNum() != varRank,
        OP_LOGE(context, "index rank must equal var rank, got %zu vs %zu",
                idxShape->GetDimNum(), varRank),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(srcShape->GetDimNum() != varRank,
        OP_LOGE(context, "src rank must equal var rank, got %zu vs %zu",
                srcShape->GetDimNum(), varRank),
        return ge::GRAPH_FAILED);

    // 5. dim ∈ [-rank, rank-1]，负值归一化
    auto attrs = context->GetAttrs();
    int64_t dim = 0;
    if (attrs != nullptr) {
        const auto* dimPtr = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DIM);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    int64_t rank = static_cast<int64_t>(varRank);
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(dim < 0 || dim >= rank,
        OP_LOGE(context, "dim must be in [-%ld, %ld], got %ld", rank, rank - 1, dim),
        return ge::GRAPH_FAILED);

    // 3. index.size(d) <= src.size(d)（所有 d）；4. index.size(d) <= var.size(d)（d != dim）
    for (size_t d = 0; d < varRank; d++) {
        int64_t idxDim = idxShape->GetDim(d);
        int64_t varDim = varShape->GetDim(d);
        int64_t srcDim = srcShape->GetDim(d);
        if (idxDim < 0 || srcDim < 0 || varDim < 0) {
            continue;  // 动态 shape 未知 dim，跳过
        }
        OP_CHECK_IF(idxDim > srcDim,
            OP_LOGE(context, "index.size(%zu)=%ld must <= src.size(%zu)=%ld", d, idxDim, d, srcDim),
            return ge::GRAPH_FAILED);
        if (static_cast<int64_t>(d) != dim) {
            OP_CHECK_IF(idxDim > varDim,
                OP_LOGE(context, "index.size(%zu)=%ld must <= var.size(%zu)=%ld (d != dim)",
                        d, idxDim, d, varDim),
                return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CustomScatterAdd).InferShape(InferShapeCustomScatterAdd);
}  // namespace ops
