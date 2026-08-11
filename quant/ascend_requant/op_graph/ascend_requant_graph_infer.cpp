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
// ascend_requant_package/op_graph/ascend_requant_graph_infer.cpp
// =============================================================================
//
// ROLE: Graph-level data type inference for the AscendRequant operator.
//   When the Graph Engine (GE) constructs a computational graph, it needs to
//   know the output data types of each node before execution. This file
//   registers a type inference function that tells GE: "the output dtype is
//   the same as the first input's dtype."
//
//   This inference function is loaded via op_build and used by the graph
//   compiler (GE) to propagate data types through the graph. It is NOT
//   executed on the device — it's a host-side graph compilation step.
//
//   The INFER_SHAPE equivalent is in op_host/ascend_requant_infershape.cpp.
//
// CONTENTS:
//   - InferDataTypeForAscendRequant() — the type inference function
//   - IMPL_OP(AscendRequant).InferDataType(...) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — IMPL_OP macro argument, function name suffix
//   snake_case   : ascend_requant  — filename
//   UPPER_SNAKE  : ASCEND_REQUANT  — (not used directly)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   AscendRequant → FooBar                  (IMPL_OP, function name suffix)
//   InferDataTypeForAscendRequant → InferDataTypeForFooBar
//   ascend_requant_graph_infer → foo_bar_graph_infer (filename)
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
// InferDataTypeForAscendRequant(context) — data type inference callback
//
// Per proto.md §4: y.dtype is always int8 (promotion=fixed, independent of x dtype).
//
// Parameters:
//   context — InferDataTypeContext that provides access to input dtypes
//             and allows setting output dtypes
//
// Returns:
//   ge::graphStatus — ge::GRAPH_SUCCESS on success
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForAscendRequant(gert::InferDataTypeContext *context)
{
    // Interface stub: y.dtype is always DT_INT8 (proto.md §4: promotion=fixed).
    context->SetOutputDataType(0, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;

    // [REF_SAMPLE] Original sample derivation logic (preserved for reference):
    // const ge::DataType xDataType = context->GetInputDataType(0);
    // context->SetOutputDataType(0, xDataType);
    // return ge::GRAPH_SUCCESS;
}

IMPL_OP(AscendRequant).InferDataType(InferDataTypeForAscendRequant);
} // namespace ops
