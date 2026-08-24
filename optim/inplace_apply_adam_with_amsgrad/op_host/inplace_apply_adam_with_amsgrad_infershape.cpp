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
// inplace_apply_adam_with_amsgrad_package/op_host/inplace_apply_adam_with_amsgrad_infershape.cpp
// =============================================================================
//
// ROLE: Shape inference for the InplaceApplyAdamWithAmsgrad operator.
//   Registered both as
//   - IMPL_OP_INFERSHAPE(InplaceApplyAdamWithAmsgrad).InferShape(...) below,
//     and
//   - bound into the OpDef via SetInferShape in
//     op_host/inplace_apply_adam_with_amsgrad_def.cpp (proto.md §1).
//
//   Interface stub: the signature follows proto.md (§4 Shape contract:
//   var/m/v/vhat outputs are in-place aliases of the same-name inputs,
//   var/m/v/vhat/grad share one shape; scalar hyper-params are rank-0/[1]);
//   the body keeps no inference logic yet (implemented by the GEIR phase).
//   The original sample inference logic of the copied project is preserved
//   as `// [REF_SAMPLE]` comments.
//
// CONTENTS:
//   - InferShape4InplaceApplyAdamWithAmsgrad() — shape inference function (stub)
//   - IMPL_OP_INFERSHAPE(InplaceApplyAdamWithAmsgrad).InferShape(...) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — IMPL_OP_INFERSHAPE argument, function suffix
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//
// =============================================================================

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"

using namespace ge;

namespace ops {

namespace {
// Indices of state-tensor inputs (var/m/v/vhat/grad share one state shape).
constexpr size_t kStateSlots[] = {0UL, 1UL, 2UL, 3UL, 10UL};
// Indices of scalar-hyperparam inputs (beta1_power/beta2_power/lr/beta1/beta2/epsilon).
constexpr size_t kScalarSlots[] = {4UL, 5UL, 6UL, 7UL, 8UL, 9UL};
// Number of in-place outputs (var/m/v/vhat).
constexpr size_t kNumOutputs = 4UL;

// V2 gert Shape represents an unknown rank as a single dim holding the
// UNKNOWN_DIM_NUM sentinel (see graph/types.h). This matches the role's
// UNKNOWN_RANK identification rule for the V2 gert path.
inline bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1UL && shape.GetDim(0) == ge::UNKNOWN_DIM_NUM;
}
} // namespace

// ---------------------------------------------------------------------------
// InferShape4InplaceApplyAdamWithAmsgrad(context) — shape inference function
//
// proto.md §4 Shape contract + DESIGN §3.1:
//   - 4 outputs (var/m/v/vhat) are in-place aliases of the same-name inputs,
//     so output[i].shape = input[i].shape for i in 0..3.
//   - Validation (DESIGN §3.1 校验1/2):
//       1) var/m/v/vhat/grad (slots 0/1/2/3/10) must share one shape; a
//          mismatch returns GRAPH_FAILED (shape_mismatch).
//       2) the six scalar hyperparams (slots 4..9) must be rank-0 or [1];
//          any other shape returns GRAPH_FAILED (shape_mismatch).
//   - When var is unknown rank (dynamic graph), strict checks are deferred to
//     runtime and UNKNOWN_RANK is propagated to all 4 outputs (DESIGN §3.1
//     边界: 全动态 shape / 未知维 — 逐维原样拷贝).
// ---------------------------------------------------------------------------
ge::graphStatus InferShape4InplaceApplyAdamWithAmsgrad(gert::InferShapeContext* context)
{
    // [REF_SAMPLE] ---- original sample inference logic (kept for reference) ----
    // [REF_SAMPLE] // GetInputShape(0): reads the shape of the first input (index 0 = x)
    // [REF_SAMPLE] const gert::Shape* input_shape = context->GetInputShape(0);
    // [REF_SAMPLE] OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);
    // [REF_SAMPLE]
    // [REF_SAMPLE] // GetOutputShape(0): gets a mutable reference to output y's shape descriptor
    // [REF_SAMPLE] gert::Shape* output_shape = context->GetOutputShape(0);
    // [REF_SAMPLE] OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
    // [REF_SAMPLE]
    // [REF_SAMPLE] // Copy: output shape = input shape (element-wise, scale/bias are broadcast)
    // [REF_SAMPLE] *output_shape = *input_shape;
    // [REF_SAMPLE]
    // [REF_SAMPLE] return ge::GRAPH_SUCCESS;
    // [REF_SAMPLE] ---- end of original sample inference logic ----

    const gert::Shape* varShape = context->GetInputShape(0UL);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    const bool varUnknown = IsUnknownRank(*varShape);

    // 校验1: five-tensor same-shape (deferred when var is unknown rank).
    if (!varUnknown) {
        for (const size_t slot : kStateSlots) {
            if (slot == 0UL) {
                continue;
            }
            const gert::Shape* slotShape = context->GetInputShape(slot);
            OP_CHECK_NULL_WITH_CONTEXT(context, slotShape);
            if (*slotShape != *varShape) {
                OP_LOGE(context->GetNodeName(), "shape_mismatch: state input %zu differs from var", slot);
                return ge::GRAPH_FAILED;
            }
        }
    }

    // 校验2: scalar hyperparams rank-0 or [1] (unknown-rank scalars deferred).
    for (const size_t slot : kScalarSlots) {
        const gert::Shape* slotShape = context->GetInputShape(slot);
        OP_CHECK_NULL_WITH_CONTEXT(context, slotShape);
        if (IsUnknownRank(*slotShape)) {
            continue;
        }
        const size_t rank = slotShape->GetDimNum();
        if (rank == 0UL) {
            continue;
        }
        if (rank == 1UL && slotShape->GetDim(0) == 1) {
            continue;
        }
        OP_LOGE(context->GetNodeName(), "shape_mismatch: scalar input %zu rank=%zu is neither rank-0 nor [1]", slot,
                rank);
        return ge::GRAPH_FAILED;
    }

    // 逐输出: output[i] = same-name input[i] (in-place alias, shape passthrough).
    for (size_t i = 0UL; i < kNumOutputs; ++i) {
        const gert::Shape* inShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        gert::Shape* outShape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *inShape;
    }
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP_INFERSHAPE(InplaceApplyAdamWithAmsgrad).InferShape(func):
//   Registers InferShape4InplaceApplyAdamWithAmsgrad as the shape inference
//   function for the InplaceApplyAdamWithAmsgrad operator type.
IMPL_OP_INFERSHAPE(InplaceApplyAdamWithAmsgrad).InferShape(InferShape4InplaceApplyAdamWithAmsgrad);

} // namespace ops
