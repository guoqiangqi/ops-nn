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
// inplace_apply_adam_with_amsgrad_package/op_graph/inplace_apply_adam_with_amsgrad_proto.h
// =============================================================================
//
// ROLE: Graph IR operator prototype registration for InplaceApplyAdamWithAmsgrad.
//   This file defines the operator's interface for the CANN Graph Engine (GE)
//   IR layer (GEIR path), matching
//   docs/InplaceApplyAdamWithAmsgrad/develop/proto.md:
//   - Registered op type: InplaceApplyAdamWithAmsgrad
//   - 11 inputs: var, m, v, vhat, beta1_power, beta2_power, lr, beta1,
//     beta2, epsilon, grad (TensorType {DT_FLOAT, DT_FLOAT16})
//   - 4 outputs: var, m, v, vhat (in-place aliases of the same-name inputs)
//   - 1 attr: use_locking (Bool, default false)
//
//   The REG_OP macro defines the operator's schema for graph-level
//   compilation (type checking at graph construction, shape inference,
//   graph optimization passes).
//
//   The original sample registration of the copied project is preserved
//   below as `// [REF_SAMPLE]` comments.
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — REG_OP macro argument, OP_END_FACTORY_REG
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — header guard (used in this file)
//
// KEY MACRO: REG_OP(OpType)
//   Begins an operator registration block. Chained calls define inputs,
//   outputs, and attributes. OP_END_FACTORY_REG(OpType) closes the block.
//
// =============================================================================

#ifndef INPLACE_APPLY_ADAM_WITH_AMSGRAD_PROTO_H
#define INPLACE_APPLY_ADAM_WITH_AMSGRAD_PROTO_H

#include "graph/operator_reg.h" // REG_OP, OP_END_FACTORY_REG, TensorType macros

namespace ge {

// ---------------------------------------------------------------------------
// REG_OP(InplaceApplyAdamWithAmsgrad) — operator proto registration block
//
// Inputs (proto.md order): var, m, v, vhat, beta1_power, beta2_power, lr,
//   beta1, beta2, epsilon, grad — all DT_FLOAT/DT_FLOAT16.
//   var/m/v/vhat/grad share the state shape; beta1_power/beta2_power/lr/
//   beta1/beta2/epsilon are scalar hyper-params (rank-0 or [1]).
// Outputs (proto.md order): var, m, v, vhat — in-place aliases of the
//   same-name inputs (shape/dtype follow the corresponding input).
// Attr: use_locking (Bool, default false) — TF-aligned placeholder attr.
// ---------------------------------------------------------------------------
REG_OP(InplaceApplyAdamWithAmsgrad)
    .INPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(m, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(v, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(vhat, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(beta1_power, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(beta2_power, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(lr, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(beta1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(beta2, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(epsilon, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(m, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(v, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(vhat, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(InplaceApplyAdamWithAmsgrad)

// [REF_SAMPLE] ---- original sample registration (kept for reference) ----
// [REF_SAMPLE] REG_OP(InplaceApplyAdamWithAmsgrad)
// [REF_SAMPLE]     .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
// [REF_SAMPLE]     .INPUT(scale, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
// [REF_SAMPLE]     .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
// [REF_SAMPLE]     .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
// [REF_SAMPLE]     .ATTR(axis, Int, 1L)
// [REF_SAMPLE]     .ATTR(num_axes, Int, 1L)
// [REF_SAMPLE]     .ATTR(scale_from_blob, Bool, true)
// [REF_SAMPLE]     .OP_END_FACTORY_REG(InplaceApplyAdamWithAmsgrad)
// [REF_SAMPLE] ---- end of original sample registration ----
} // namespace ge

#endif
