// [REF_SAMPLE] BEGIN: original sample host infer-shape implementation (disabled)
#if 0
// =============================================================================
// bn_training_reduce_package/op_host/bn_training_reduce_infershape.cpp
// =============================================================================
//
// ROLE: Shape inference for the BNTrainingReduce operator.
//   When the Graph Engine compiles a graph with dynamic shapes (or when
//   shape propagation is needed), it calls the infer-shape function to
//   determine the output shape from the input shapes.
//
//   For BNTrainingReduce (y = x * scale + bias), the output shape is identical
//   to the input x's shape because scale and bias are broadcast to x.
//   This is the simplest case of shape inference — a direct copy.
//
// CONTENTS:
//   - InferShape4BNTrainingReduce() — copies input shape to output shape
//   - IMPL_OP_INFERSHAPE(BNTrainingReduce).InferShape(...) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : BNTrainingReduce   — IMPL_OP_INFERSHAPE argument, function name suffix
//   snake_case   : bn_training_reduce  — filename
//   UPPER_SNAKE  : BN_TRAINING_REDUCE  — (not used directly)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   BNTrainingReduce → FooBar                           (IMPL_OP_INFERSHAPE, function suffix)
//   InferShape4BNTrainingReduce → InferShape4FooBar     (function name)
//   bn_training_reduce_infershape → foo_bar_infershape   (filename)
//
//   For operators that change shape (e.g., reshape, concat), the infer shape
//   function would compute the output shape based on input shapes and attributes.
//   For element-wise ops like BNTrainingReduce, output shape = input shape.
//
// =============================================================================

#include "register/op_impl_registry.h"                  // IMPL_OP_INFERSHAPE macro
#include "exe_graph/runtime/infer_shape_context.h"      // InferShapeContext, gert::Shape
#include "op_common/log/log.h"                          // OP_CHECK_NULL_WITH_CONTEXT macro

using namespace ge;

namespace ops {

// ---------------------------------------------------------------------------
// InferShape4BNTrainingReduce(context) — shape inference function
//
// Copies the shape of input[0] (x) to output[0] (y).
// This works because BNTrainingReduce is element-wise with broadcasting:
// the output always has the same shape as the primary input x.
//
// Parameters:
//   context — InferShapeContext providing access to input shapes and
//             allowing setting of output shapes
//
// Returns:
//   ge::graphStatus — ge::GRAPH_SUCCESS on success
//
// MACRO: OP_CHECK_NULL_WITH_CONTEXT(context, ptr)
//   Checks that ptr is not null; if null, logs an error with context info
//   and returns GRAPH_FAILED.
//
// To create FooBar: rename to InferShape4FooBar.
//   For element-wise ops, this copy logic works unchanged.
//   For shape-changing ops, compute output shape from input shapes + attrs.
// ---------------------------------------------------------------------------
static ge::graphStatus InferShape4BNTrainingReduce(gert::InferShapeContext* context)
{
    // GetInputShape(0): reads the shape of the first input (index 0 = x)
    const gert::Shape* input_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);

    // GetOutputShape(0): gets a mutable reference to output y's shape descriptor
    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    // Copy: output shape = input shape (element-wise, scale/bias are broadcast)
    *output_shape = *input_shape;

    return ge::GRAPH_SUCCESS;
}

// IMPL_OP_INFERSHAPE(BNTrainingReduce).InferShape(func):
//   Registers InferShape4BNTrainingReduce as the shape inference function
//   for the BNTrainingReduce operator type.
//   To create FooBar: change BNTrainingReduce → FooBar.
IMPL_OP_INFERSHAPE(BNTrainingReduce).InferShape(InferShape4BNTrainingReduce);

} // namespace ops
#endif
// [REF_SAMPLE] END: original sample host infer-shape implementation
