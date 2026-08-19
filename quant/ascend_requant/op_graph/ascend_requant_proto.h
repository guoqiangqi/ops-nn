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
//   - Input tensors: x (required), req_scale (required)
//   - Output tensor: y
//   - Attribute: relu_flag (bool, default=false)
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
//   Supported dtypes: INT32
//   This is the primary INT32 accumulated result to be requantized.
//
// INPUT(req_scale): The requantization scale tensor
//   Supported dtypes: UINT64
//   Broadcast-compatible with x via numpy broadcast rules.
//
// OUTPUT(y): The output tensor
//   Supported dtypes: INT8. Shape is always the same as x.
//
// ATTR(relu_flag, Bool, false): Whether to fuse ReLU after requantization
//   Default value: false
//   true: negative values are zeroed (fused ReLU)
//
// OP_END_FACTORY_REG(AscendRequant): Closes the REG_OP block.
//   Must match the operator type name from REG_OP.
// ---------------------------------------------------------------------------
REG_OP(AscendRequant)
    .INPUT(x, TensorType({DT_INT32}))
    .INPUT(req_scale, TensorType({DT_UINT64}))
    .OUTPUT(y, TensorType({DT_INT8}))
    .ATTR(relu_flag, Bool, false)
    .OP_END_FACTORY_REG(AscendRequant)
} // namespace ge

#endif
