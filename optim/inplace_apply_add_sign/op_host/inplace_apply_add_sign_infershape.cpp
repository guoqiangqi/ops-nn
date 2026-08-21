/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_infershape.cpp
 * \brief inplace_apply_add_sign_infershape source file
 */
#include "register/op_impl_registry.h"

#include <cstdint>
#include <vector>

#include "graph/types.h"

using namespace ge;

namespace ops {

namespace {

// [REF_SAMPLE] —— original sample helper (kept as reference, NOT executed) ——
// bool IsUnknownRank(const gert::Shape* shape)
// {
//     return shape != nullptr && shape->GetDimNum() == 1 &&
//            shape->GetDim(0) == ge::UNKNOWN_DIM_NUM;
// }

} // namespace

// InferShapeForInplaceApplyAddSign: GE shape inference callback.
//   Derivation (proto.md §4): var_out.shape = var.shape, m_out.shape = m.shape.
//   When either var or m is unknown rank, both outputs inherit unknown rank
//   because var.shape == m.shape (merge constraint).
//   Parameters:
//     context — [in/out] provides input shapes and accepts the output shape.
//   Returns: ge::GRAPH_SUCCESS on valid derivation, GRAPH_FAILED on null inputs.
static ge::graphStatus InferShapeForInplaceApplyAddSign(gert::InferShapeContext* context)
{
    // [REF_SAMPLE] —— original sample shape-inference logic (kept as reference, NOT executed) ——
    // const gert::Shape* xShape = context->GetInputShape(0);
    // const gert::Shape* yShape = context->GetInputShape(1);
    // gert::Shape* zShape = context->GetOutputShape(0);
    // if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
    //     return GRAPH_FAILED;
    // }
    // if (IsUnknownRank(xShape) || IsUnknownRank(yShape)) {
    //     zShape->SetDimNum(1);
    //     zShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
    //     return GRAPH_SUCCESS;
    // }
    // const size_t rank = xShape->GetDimNum();
    // if (rank != yShape->GetDimNum()) {
    //     return GRAPH_FAILED;
    // }
    // std::vector<int64_t> outputDims(rank);
    // for (size_t i = 0; i < rank; ++i) {
    //     const int64_t xDim = xShape->GetDim(i);
    //     const int64_t yDim = yShape->GetDim(i);
    //     if (xDim == yDim) {
    //         outputDims[i] = xDim;
    //     } else if (xDim == ge::UNKNOWN_DIM) {
    //         outputDims[i] = yDim;
    //     } else if (yDim == ge::UNKNOWN_DIM) {
    //         outputDims[i] = xDim;
    //     } else {
    //         return GRAPH_FAILED;
    //     }
    // }
    // zShape->SetDimNum(rank);
    // for (size_t i = 0; i < rank; ++i) {
    //     zShape->SetDim(i, outputDims[i]);
    // }

    const gert::Shape* varShape = context->GetInputShape(0);
    const gert::Shape* mShape = context->GetInputShape(1);
    gert::Shape* varOutShape = context->GetOutputShape(0);
    gert::Shape* mOutShape = context->GetOutputShape(1);
    if (varShape == nullptr || mShape == nullptr ||
        varOutShape == nullptr || mOutShape == nullptr) {
        return GRAPH_FAILED;
    }

    // Unknown rank: a 1-D shape whose only dim is UNKNOWN_DIM_NUM.
    // If either var or m is unknown rank, both outputs inherit it
    // (var.shape == m.shape merge constraint, proto.md §4).
    const auto isUnknownRank = [](const gert::Shape* s) -> bool {
        return s->GetDimNum() == 1U && s->GetDim(0) == ge::UNKNOWN_DIM_NUM;
    };
    if (isUnknownRank(varShape) || isUnknownRank(mShape)) {
        varOutShape->SetDimNum(1);
        varOutShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
        mOutShape->SetDimNum(1);
        mOutShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
        return GRAPH_SUCCESS;
    }

    // var_out.shape = var.shape (in-place update, proto.md §4)
    varOutShape->SetDimNum(varShape->GetDimNum());
    for (size_t i = 0; i < varShape->GetDimNum(); ++i) {
        varOutShape->SetDim(i, varShape->GetDim(i));
    }

    // m_out.shape = m.shape (in-place update, proto.md §4)
    mOutShape->SetDimNum(mShape->GetDimNum());
    for (size_t i = 0; i < mShape->GetDimNum(); ++i) {
        mOutShape->SetDim(i, mShape->GetDim(i));
    }

    return GRAPH_SUCCESS;
}

// IMPL_OP_INFERSHAPE(InplaceApplyAddSign).InferShape(...): registers the shape
// inference function for the operator named "InplaceApplyAddSign" at static init.
IMPL_OP_INFERSHAPE(InplaceApplyAddSign).InferShape(InferShapeForInplaceApplyAddSign);

} // namespace ops
