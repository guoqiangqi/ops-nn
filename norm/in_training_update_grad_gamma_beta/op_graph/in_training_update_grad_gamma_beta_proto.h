/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_graph/in_training_update_grad_gamma_beta_proto.h
 * =============================================================================
 * Role: Operator prototype (IR node) declaration for INTrainingUpdateGradGammaBeta.
 *        Uses the REG_OP macro to register the INTrainingUpdateGradGammaBeta operator node with
 *        the GE (Graph Engine) operator registry.  This defines the operator's
 *        signature: number of inputs/outputs, their names, and supported data types.
 *
 * Contents:
 *   - Include guard: IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H
 *   - The INTrainingUpdateGradGammaBeta registration declares:
 *       INPUT  res_gamma: float32 (sum(dy * x_norm) per-(N,C) partial sums)
 *       INPUT  res_beta:  float32 (sum(dy) per-(N,C) partial sums)
 *       OUTPUT pd_gamma:  float32 (gamma gradient, shape = res_gamma with dim0 = 1)
 *       OUTPUT pd_beta:   float32 (beta gradient, shape = pd_gamma)
 *     The factory-registration terminator finalises registration.
 *
 * Why this is needed:
 *   The REG_OP macro generates the C++ class that represents INTrainingUpdateGradGammaBeta in the
 *   GE computation graph.  GE uses this when parsing IR descriptions or when
 *   users construct graphs programmatically (as in the geir test).
 *
 * Signature authority (canndev ops-nn op_nn_proto_extend.h, REQUIREMENTS §5.7):
 *   the canndev IR registers this operator with inputs res_gamma / res_beta
 *   and outputs pd_gamma / pd_beta, every port TensorType({DT_FLOAT}).
 *   Port names and the dtype set below are transcribed verbatim from that
 *   authority. The registered optype spelling is the exact canndev IR name
 *   `INTrainingUpdateGradGammaBeta` (CMakeLists package_name, OpDef OP_ADD,
 *   IMPL_OP_* registrations and the kernel build resolve by exact op-type
 *   match against it).  The fp32-only TensorType is the GE graph-mode mirror
 *   of the OpDef dtype contract (spec.yaml dtype_policy.supported_combinations
 *   has exactly one fp32 row) and is what rejects non-fp32 input/output port
 *   dtypes during graph construction.
 *   NOTE: keep the header comment free of literal registration macro pairs —
 *   TTK's GEIR proto scanner extracts
 *   the operator class name from the first such pair it finds in the header,
 *   so a quoted canndev spelling (INTrainingUpdateGradGammaBeta) here would
 *   override the real declaration below.
 *
 * Operator name variants:
 *   - Operator type: INTrainingUpdateGradGammaBeta
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 *   - camelCase:    inTrainingUpdateGradGammaBeta
 *
 * To create a new operator (e.g. FooBar), replace:
 *   IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H → FOO_BAR_PROTO_H
 *   The registered operator name: INTrainingUpdateGradGammaBeta → FooBar
 *   Update the factory-registration terminator to the target operator type.
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H

// operator_reg.h: provides REG_OP, TensorType, INPUT, OUTPUT, OP_END_FACTORY_REG.
#include "graph/operator_reg.h"

namespace ge {

/**
 * The declaration below registers a GE IR node type named "INTrainingUpdateGradGammaBeta".
 *
 *   .INPUT(res_gamma, TensorType({DT_FLOAT})): first operand, named "res_gamma",
 *     accepts float32 only (per-(N,C) partial sums of dy * x_norm).
 *   .INPUT(res_beta, TensorType({DT_FLOAT})): second operand, named "res_beta",
 *     accepts float32 only (per-(N,C) partial sums of dy).
 *   .OUTPUT(pd_gamma, TensorType({DT_FLOAT})): gamma gradient, named "pd_gamma",
 *     shape = res_gamma.shape with dim0 set to 1 (axis=0 + keepdims).
 *   .OUTPUT(pd_beta, TensorType({DT_FLOAT})): beta gradient, named "pd_beta",
 *     shape identical to pd_gamma.
 *   The factory-registration terminator completes registration so the
 *     node can be instantiated via op::INTrainingUpdateGradGammaBeta("name").
 */
#ifndef OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
#define OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
REG_OP(INTrainingUpdateGradGammaBeta)
    .INPUT(res_gamma, TensorType({DT_FLOAT}))
    .INPUT(res_beta, TensorType({DT_FLOAT}))
    .OUTPUT(pd_gamma, TensorType({DT_FLOAT}))
    .OUTPUT(pd_beta, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateGradGammaBeta)
#endif // OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
} // namespace ge

#endif
