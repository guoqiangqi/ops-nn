// [REF_SAMPLE] BEGIN: original sample graph infer logic (disabled)
#if 0
// =============================================================================
// bn_training_reduce_package/op_graph/bn_training_reduce_graph_infer.cpp
// =============================================================================
//
// ROLE: Graph-level data type inference for the BNTrainingReduce operator.
//   When the Graph Engine (GE) constructs a computational graph, it needs to
//   know the output data types of each node before execution. This file
//   registers a type inference function that tells GE: "the output dtype is
//   the same as the first input's dtype."
//
//   This inference function is loaded via op_build and used by the graph
//   compiler (GE) to propagate data types through the graph. It is NOT
//   executed on the device — it's a host-side graph compilation step.
//
//   The INFER_SHAPE equivalent is in op_host/bn_training_reduce_infershape.cpp.
//
// CONTENTS:
//   - InferDataTypeForBNTrainingReduce() — the type inference function
//   - IMPL_OP(BNTrainingReduce).InferDataType(...) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : BNTrainingReduce   — IMPL_OP macro argument, function name suffix
//   snake_case   : bn_training_reduce  — filename
//   UPPER_SNAKE  : BN_TRAINING_REDUCE  — (not used directly)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   BNTrainingReduce → FooBar                  (IMPL_OP, function name suffix)
//   InferDataTypeForBNTrainingReduce → InferDataTypeForFooBar
//   bn_training_reduce_graph_infer → foo_bar_graph_infer (filename)
//
// KEY MACRO: IMPL_OP(OpType).InferDataType(func)
//   Registers func as the data type inference callback for OpType.
//   The callback receives an InferDataTypeContext and can read input types
//   and set output types.
//
// =============================================================================

#include "register/op_impl_registry.h"  // IMPL_OP macro for operator registration

using namespace ge;

namespace ops {

// ---------------------------------------------------------------------------
// InferDataTypeForBNTrainingReduce(context) — data type inference callback
//
// For BNTrainingReduce (y = x * scale + bias), the output dtype is the same as
// the first input's (x's) dtype. This is correct because the operator is
// element-wise and does not change the data type.
//
// Parameters:
//   context — InferDataTypeContext that provides access to input dtypes
//             and allows setting output dtypes
//
// Returns:
//   ge::graphStatus — ge::GRAPH_SUCCESS on success
//
// To create FooBar: rename to InferDataTypeForFooBar.
//   For most element-wise ops, output dtype = input[0] dtype is correct.
//   For ops that change dtype (e.g., Cast), set different output type(s).
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForBNTrainingReduce(gert::InferDataTypeContext *context)
{
    // GetInputDataType(0): read the dtype of the first input (index 0 = x)
    const ge::DataType xDataType = context->GetInputDataType(0);
    // SetOutputDataType(0, dtype): set output y's dtype to match input x
    context->SetOutputDataType(0, xDataType);
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP(BNTrainingReduce).InferDataType(func):
//   Registers InferDataTypeForBNTrainingReduce as the type inference function
//   for the BNTrainingReduce operator type.
//   To create FooBar: change BNTrainingReduce → FooBar.
IMPL_OP(BNTrainingReduce).InferDataType(InferDataTypeForBNTrainingReduce);
} // namespace ops
#endif
// [REF_SAMPLE] END: original sample graph infer logic

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ge {
graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(0);
    gert::Shape* sumShape = context->GetOutputShape(0);
    gert::Shape* squareSumShape = context->GetOutputShape(1);
    if (xShape == nullptr || xDesc == nullptr || sumShape == nullptr || squareSumShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce requires input x and two outputs.");
        return GRAPH_FAILED;
    }

    const bool isUnknownRank = xShape->GetDimNum() == 1 && xShape->GetDim(0) == UNKNOWN_DIM_NUM;
    if (isUnknownRank) {
        *sumShape = *xShape;
        *squareSumShape = *xShape;
        return GRAPH_SUCCESS;
    }
    if (xShape->GetDimNum() != 4) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x rank must be 4, but got %zu.",
                xShape->GetDimNum());
        return GRAPH_FAILED;
    }
    if (xDesc->GetOriginFormat() != FORMAT_NCHW) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x format must be NCHW, but got %d.",
                static_cast<int32_t>(xDesc->GetOriginFormat()));
        return GRAPH_FAILED;
    }

    const int64_t channel = xShape->GetDim(1);
    sumShape->SetDimNum(1);
    sumShape->SetDim(0, channel);
    squareSumShape->SetDimNum(1);
    squareSumShape->SetDim(0, channel);
    return GRAPH_SUCCESS;
}

graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const DataType xDataType = context->GetInputDataType(0);
    if (xDataType != DT_FLOAT16 && xDataType != DT_BF16 && xDataType != DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x dtype is not supported: %d.",
                static_cast<int32_t>(xDataType));
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set BNTrainingReduce sum output dtype.");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(1, DT_FLOAT) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set BNTrainingReduce square_sum output dtype.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
IMPL_OP_INFERSHAPE(BNTrainingReduce).InferShape(ge::InferShape);
IMPL_OP(BNTrainingReduce).InferDataType(ge::InferDataType);
} // namespace ops
