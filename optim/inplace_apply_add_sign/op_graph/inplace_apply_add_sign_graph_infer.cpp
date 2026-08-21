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
 * \file inplace_apply_add_sign_graph_infer.cpp
 * \brief inplace_apply_add_sign graph infer source file
 */
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

// InferDataTypeForInplaceApplyAddSign: GE data-type inference callback.
//   Derivation (proto.md §2): var_out.dtype = var.dtype, m_out.dtype = m.dtype.
//   Rejects (returns GRAPH_FAILED) when var.dtype != m.dtype (dtype mismatch).
//   Parameters:
//     context — [in/out] inference context (provides input dtypes, accepts the
//               computed output dtype).
//   Returns: ge::GRAPH_SUCCESS on valid derivation, GRAPH_FAILED on mismatch.
static ge::graphStatus InferDataTypeForInplaceApplyAddSign(gert::InferDataTypeContext *context)
{
    // [REF_SAMPLE] —— original sample dtype-inference logic (kept as reference, NOT executed) ——
    // const ge::DataType xDataType = context->GetInputDataType(0);
    // const ge::DataType yDataType = context->GetInputDataType(1);
    // if (xDataType != yDataType) {
    //     return ge::GRAPH_FAILED;
    // }
    // context->SetOutputDataType(0, xDataType);

    const ge::DataType varDataType = context->GetInputDataType(0);
    const ge::DataType mDataType = context->GetInputDataType(1);
    if (varDataType != mDataType) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, varDataType);
    context->SetOutputDataType(1, mDataType);
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP(InplaceApplyAddSign).InferDataType(...): registers the dtype inference
// function for the operator named "InplaceApplyAddSign" at static init time.
IMPL_OP(InplaceApplyAddSign).InferDataType(InferDataTypeForInplaceApplyAddSign);

} // namespace ops
