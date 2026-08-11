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
// ascend_requant_package/op_host/ascend_requant_infershape.cpp
// =============================================================================
//
// ROLE: Shape inference for the AscendRequant operator (both V1 and V2 paths).
//
//   The Graph Engine (GE) has two shape-inference code paths:
//   - V1 InferShapeAndType: registered via COMMON_INFER_FUNC_REG, invoked as
//     "InferShapeFuncV1" during the InferShapeAndType pass of AddGraph. It
//     receives a ge::Operator and sets the output TensorDesc shape.
//   - V2 gert InferShape: registered via IMPL_OP_INFERSHAPE().InferShape(),
//     invoked on the V2 route. It receives a gert::InferShapeContext and
//     writes the gert::Shape of the output.
//
//   Per the GEIR develop contract §2: "V1 InferShapeAndType() 只承担 V1 Shape,
//   V2 gert InferShape 只写 Shape; 需要自定义 dtype 时两条路径都使用独立
//   gert InferDataType 注册." Output dtype (fixed INT8) is handled by the
//   separately registered gert InferDataType (ascend_requant_graph_infer.cpp),
//   so neither shape-inference path below sets the dtype.
//
//   For AscendRequant the output shape equals the input x shape
//   (y.shape = x.shape, DESIGN §3.1 / spec.yaml outputs[0].shape_rule);
//   req_scale does NOT participate in the output shape — its numpy broadcast
//   to x happens inside the Kernel (spec.yaml broadcast.kind: numpy).
//
//   Both paths additionally enforce the rank constraint
//   rank(req_scale) <= rank(x) (DESIGN §3.1 line 264 / spec.yaml
//   shape_constraints.global_constraints): when rank(req_scale) > rank(x) the
//   shapes are not numpy-broadcastable and the inference returns GRAPH_FAILED
//   (shape_mismatch) before any Kernel can be launched. The check is only
//   applied when both input ranks are statically known; when either input is
//   unknown rank the output rank depends on that unknown input and is
//   propagated as-is, deferring the concrete broadcast check to Tiling.
//
// CONTENTS:
//   - InferShapeAndType4AscendRequant() — V1 shape inference (Operator-based)
//   - COMMON_INFER_FUNC_REG(AscendRequant, ...)          — V1 registration
//   - InferShape4AscendRequant()          — V2 gert shape inference
//   - IMPL_OP_INFERSHAPE(AscendRequant).InferShape(...)  — V2 registration
//
// =============================================================================

#include "register/op_impl_registry.h"                  // IMPL_OP_INFERSHAPE macro
#include "exe_graph/runtime/infer_shape_context.h"      // InferShapeContext, gert::Shape
#include "op_common/log/log.h"                          // OP_CHECK_NULL_WITH_CONTEXT, OP_LOGE
#include "graph/operator_reg.h"                         // COMMON_INFER_FUNC_REG (V1 path)

using namespace ge;

namespace ops {

// ---------------------------------------------------------------------------
// V1 InferShapeAndType — invoked as "InferShapeFuncV1" during AddGraph
// (the actual route for this operator is V1, see GEIR_VERIFY route check).
//
// Output y.shape = x.shape; rank(req_scale) <= rank(x) enforced when both
// ranks are statically known. V1 unknown rank is ge::UNKNOWN_RANK ({-2}).
// Dtype set to DT_INT8 (interface-specified fixed output dtype).
// ---------------------------------------------------------------------------
static ge::graphStatus InferShapeAndType4AscendRequant(ge::Operator& op)
{
    const ge::TensorDesc x_desc = op.GetInputDesc(0);
    const ge::TensorDesc req_scale_desc = op.GetInputDesc(1);
    const std::vector<int64_t>& x_dims = x_desc.GetShape().GetDims();
    const std::vector<int64_t>& req_dims = req_scale_desc.GetShape().GetDims();

    // Rank check: rank(req_scale) <= rank(x). Only when both ranks are known
    // (V1 unknown rank == ge::UNKNOWN_RANK == {-2}, contract §3).
    const bool x_known = (x_dims != ge::UNKNOWN_RANK);
    const bool req_known = (req_dims != ge::UNKNOWN_RANK);
    if (x_known && req_known && req_dims.size() > x_dims.size()) {
        ge::AscendString op_name;
        (void)op.GetName(op_name);
        OP_LOGE(op_name.GetString(),
                "rank(req_scale)[%zu] must be <= rank(x)[%zu], "
                "req_scale is not broadcastable to x (shape_mismatch).",
                req_dims.size(), x_dims.size());
        return ge::GRAPH_FAILED;
    }

    // y.shape = x.shape (req_scale does not participate in output shape).
    // dtype = DT_INT8 (接口规定的旧式 dtype, contract §2: "V1 InferShapeAndType
    // 只承担 V1 Shape 和接口规定的旧式 dtype"; spec.yaml dtype_policy.promotion
    // = fixed → y.dtype 恒 INT8). A separate gert InferDataType callback is also
    // registered (ascend_requant_graph_infer.cpp) for the dtype-callback test
    // path; both set the same DT_INT8.
    ge::TensorDesc y_desc = op.GetOutputDesc(0);
    y_desc.SetShape(ge::Shape(x_dims));
    y_desc.SetOriginShape(ge::Shape(x_dims));
    y_desc.SetDataType(ge::DT_INT8);
    const ge::graphStatus ret = op.UpdateOutputDesc(0U, y_desc);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// COMMON_INFER_FUNC_REG registers a V1 InferShapeFunc (taking Operator&) for
// the AscendRequant op type. Loaded from the staging SO, it overrides the
// built-in default InferShapeFuncV1 (first registration wins).
COMMON_INFER_FUNC_REG(AscendRequant, InferShapeAndType4AscendRequant);

// ---------------------------------------------------------------------------
// V2 gert InferShape — invoked on the V2 route (writes gert::Shape only).
//
// Same rank constraint as the V1 path. V2 gert::Shape unknown rank is
// GetDimNum()==1 && GetDim(0)==ge::UNKNOWN_DIM_NUM (contract §3).
// ---------------------------------------------------------------------------
static ge::graphStatus InferShape4AscendRequant(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);

    const gert::Shape* req_scale_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, req_scale_shape);

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    const auto is_unknown_rank = [](const gert::Shape& s) -> bool {
        return s.GetDimNum() == 1U && s.GetDim(0U) == ge::UNKNOWN_DIM_NUM;
    };
    if (!is_unknown_rank(*input_shape) && !is_unknown_rank(*req_scale_shape) &&
        req_scale_shape->GetDimNum() > input_shape->GetDimNum()) {
        OP_LOGE(context->GetNodeName(),
                "rank(req_scale)[%zu] must be <= rank(x)[%zu], "
                "req_scale is not broadcastable to x (shape_mismatch).",
                req_scale_shape->GetDimNum(), input_shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // Copy: output shape = input shape (element-wise, req_scale broadcast in Kernel)
    *output_shape = *input_shape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AscendRequant).InferShape(InferShape4AscendRequant);

} // namespace ops
