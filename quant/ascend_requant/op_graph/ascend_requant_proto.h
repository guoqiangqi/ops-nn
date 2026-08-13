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
// ascend_requant_package/op_graph/ascend_requant_proto.h
// =============================================================================
//
// ROLE: Graph IR operator prototype registration for AscendRequant.
//   This file defines the AscendRequant operator's interface for the CANN
//   Graph Engine (GE) IR layer. It registers:
//   - Input tensors: x (required), scale (required), bias (optional)
//   - Output tensor: y
//   - Attributes: axis (int), num_axes (int), scale_from_blob (bool)
//
//   The REG_OP macro defines the operator's schema for graph-level
//   compilation. This is used by GE for:
//   - Type checking at graph construction time
//   - Shape inference (calls infershape registered in ascend_requant_infershape.cpp)
//   - Graph optimization passes
//
//   The TensorType({...}) lists specify which data types are allowed for
//   each tensor. These are checked at graph construction time.
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — REG_OP macro argument, OP_END_FACTORY_REG
//   snake_case   : ascend_requant  — filename
//   UPPER_SNAKE  : ASCEND_REQUANT  — header guard (used in this file)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   AscendRequant     → FooBar        (REG_OP, OP_END_FACTORY_REG)
//   ASCEND_REQUANT    → FOO_BAR       (header guard)
//   ascend_requant    → foo_bar       (filename)
//   scale           → foo           (input/output names are attribute names;
//                                     these should be semantically meaningful for the new op)
//
// KEY MACRO: REG_OP(OpType)
//   Begins an operator registration block. Chained calls define inputs,
//   outputs, and attributes. OP_END_FACTORY_REG(OpType) closes the block.
//
// =============================================================================

#ifndef ASCEND_REQUANT_PROTO_H
#define ASCEND_REQUANT_PROTO_H

#include "graph/operator_reg.h" // REG_OP, OP_END_FACTORY_REG, TensorType macros

namespace ge {

// ---------------------------------------------------------------------------
// REG_OP(AscendRequant) — operator proto registration block
//
// Defines the AscendRequant operator interface for the graph engine:
//
// INPUT(x): The input data tensor
//   Supported dtypes: FP16, FP32, BF16
//   This is the primary input that will be scaled.
//
// INPUT(scale): The scale factor tensor
//   Supported dtypes: same as x
//   Broadcast-compatible with x along the specified axis.
//   Can be scalar (1 element) or a vector/tensor matching broadcast dimensions.
//
// OPTIONAL_INPUT(bias): The bias tensor
//   Supported dtypes: same as x/scale
//   Can be omitted (nullptr) for scale-only mode: y = x * scale.
//   When present, computes: y = x * scale + bias.
//
// OUTPUT(y): The output tensor
//   Supports the same dtypes as x. Shape is always the same as x.
//
// ATTR(axis, Int, 1L): Starting axis for broadcasting scale onto x
//   Default value: 1 (broadcast starting from the second dimension)
//   Negative values count from the end (e.g., -1 = last dimension)
//
// ATTR(num_axes, Int, 1L): Number of axes scale covers
//   Default value: 1 (scale covers 1 dimension)
//   -1 means "cover from axis to end" (auto-calculate)
//   0 means scalar scale (no broadcasting)
//
// ATTR(scale_from_blob, Bool, true): How to interpret scale shape
//   true (default): scale shape inferred from Blob descriptor (axis + numAxes)
//   false: scale shape taken directly from the scale tensor dimensions
//
// OP_END_FACTORY_REG(AscendRequant): Closes the REG_OP block.
//   Must match the operator type name from REG_OP.
//
// To create FooBar:
//   - Update the name in REG_OP and OP_END_FACTORY_REG
//   - Adjust inputs/outputs to match FooBar's interface
//   - Update attribute names/defaults as needed
//   - IF_GENERATING_SO macro: leave as-is (CANN convention)
// ---------------------------------------------------------------------------
REG_OP(AscendRequant)
    .INPUT(x, TensorType({DT_INT32}))
    .INPUT(req_scale, TensorType({DT_UINT64}))
    .OUTPUT(y, TensorType({DT_INT8}))
    .ATTR(relu_flag, Bool, false)
    .OP_END_FACTORY_REG(AscendRequant)
} // namespace ge

#endif
