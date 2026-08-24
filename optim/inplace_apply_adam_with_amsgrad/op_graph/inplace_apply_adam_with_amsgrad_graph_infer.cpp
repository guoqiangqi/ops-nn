/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_graph/inplace_apply_adam_with_amsgrad_graph_infer.cpp
// =============================================================================
//
// ROLE: Graph-level data type inference for the InplaceApplyAdamWithAmsgrad
//   operator (GEIR path). Registered both as
//   - IMPL_OP(InplaceApplyAdamWithAmsgrad).InferDataType(...) below, and
//   - bound into the OpDef via SetInferDataType in
//     op_host/inplace_apply_adam_with_amsgrad_def.cpp (proto.md §1).
//
//   Interface stub: the signature follows proto.md (output dtype follows the
//   same-name input: var/m/v/vhat <- var/m/v/vhat); the body keeps no
//   inference logic yet (implemented by the GEIR phase). The original sample
//   inference logic of the copied project is preserved as `// [REF_SAMPLE]`
//   comments.
//
// CONTENTS:
//   - InferDataTypeForInplaceApplyAdamWithAmsgrad() — the type inference function (stub)
//   - IMPL_OP(InplaceApplyAdamWithAmsgrad).InferDataType(...) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — IMPL_OP macro argument, function name suffix
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//
// =============================================================================

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

namespace {
// Number of inputs (proto.md §1: 11 REQUIRED inputs).
constexpr size_t kNumInputs = 11UL;
// Number of in-place outputs (proto.md §1: 4 REQUIRED outputs var/m/v/vhat).
constexpr size_t kNumOutputs = 4UL;
} // namespace

// ---------------------------------------------------------------------------
// InferDataTypeForInplaceApplyAdamWithAmsgrad(context) — data type inference callback
//
// proto.md §1/§4 + DESIGN §3.2 (def-driven dtype, promotion=same_as_first_input):
//   - The dtype set is declared by OpDef (T ∈ {DT_FLOAT, DT_FLOAT16, DT_BF16}).
//   - All 11 inputs must share one dtype; any mismatch or unsupported dtype
//     returns GRAPH_FAILED (dtype_not_supported).
//   - The 4 in-place outputs take the same dtype as input var (#0); there is
//     no dtype promotion.
// ---------------------------------------------------------------------------
ge::graphStatus InferDataTypeForInplaceApplyAdamWithAmsgrad(gert::InferDataTypeContext* context)
{
    // [REF_SAMPLE] ---- original sample inference logic (kept for reference) ----
    // [REF_SAMPLE] // GetInputDataType(0): read the dtype of the first input (index 0 = x)
    // [REF_SAMPLE] const ge::DataType xDataType = context->GetInputDataType(0);
    // [REF_SAMPLE] // SetOutputDataType(0, dtype): set output y's dtype to match input x
    // [REF_SAMPLE] context->SetOutputDataType(0, xDataType);
    // [REF_SAMPLE] return ge::GRAPH_SUCCESS;
    // [REF_SAMPLE] ---- end of original sample inference logic ----

    const ge::DataType dtype = context->GetInputDataType(0UL); // var drives dtype
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
        OP_LOGE(context->GetNodeName(), "dtype_not_supported: var dtype=%d not in {DT_FLOAT, DT_FLOAT16, DT_BF16}",
                static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }

    // Combination consistency: inputs 1..10 must equal var dtype (§2.2 rows).
    for (size_t i = 1UL; i < kNumInputs; ++i) {
        if (context->GetInputDataType(i) != dtype) {
            OP_LOGE(context->GetNodeName(), "dtype_not_supported: input %zu dtype differs from var", i);
            return ge::GRAPH_FAILED;
        }
    }

    // 4 in-place outputs share var dtype (no promotion).
    for (size_t i = 0UL; i < kNumOutputs; ++i) {
        context->SetOutputDataType(i, dtype);
    }
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP(InplaceApplyAdamWithAmsgrad).InferDataType(func):
//   Registers InferDataTypeForInplaceApplyAdamWithAmsgrad as the type inference
//   function for the InplaceApplyAdamWithAmsgrad operator type.
IMPL_OP(InplaceApplyAdamWithAmsgrad).InferDataType(InferDataTypeForInplaceApplyAdamWithAmsgrad);
} // namespace ops
