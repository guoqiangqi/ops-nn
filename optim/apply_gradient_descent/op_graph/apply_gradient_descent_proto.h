/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of.
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_gradient_descent_proto.h
 * \brief
 */
#ifndef OPS_OPTIM_APPLY_GRADIENT_DESCENT_GRAPH_PLUGIN_PROTO_H_
#define OPS_OPTIM_APPLY_GRADIENT_DESCENT_GRAPH_PLUGIN_PROTO_H_
#include "graph/operator_reg.h"
namespace ge {
/**
 *@brief Updates "var" by subtracting 'alpha' * 'delta' from it.
 *   var -= delta * alpha
 *
 *@attention Constraints:
 *  the input tensors must have the same shape: the shapes of input "var",
 *  input "delta" and output "var" must be exactly the same (a 0-d scalar and
 *  a 1-element tensor are compared as {1} after normalization).
 *  The dtypes of "var", "alpha", "delta" and output "var" must be the same,
 *  and only float32, float16 and bfloat16 are supported.
 *  "alpha" must be a scalar (a 0-d tensor or a 1-element tensor); its single
 *  element value is used for the computation.
 *  Inputs and outputs are in ND format with rank 0~8; inputs with a rank
 *  greater than 8 are outside the supported domain.
 *  Empty tensors (any dimension of 0, i.e. 0 elements) are not supported and
 *  are rejected at the tiling stage.
 *  Inputs must be contiguous dense tensors: the operator reads and writes
 *  memory by linear offsets and does not read strides.
 *
 *@par Inputs:
 *@li var: A mutable tensor. Should be from a Variable().
 *@li alpha: A scalar (a 0-d tensor or a 1-element tensor); the value is
 *  broadcast to all elements. Has the same type as "var".
 *@li delta: A tensor for the change. Has the same type as "var".
 *
 *@par Attributes:
 * use_locking: An optional bool. Defaults to "False".
 *     If "True", updating of the "var" tensors is protected
 *     by a lock; otherwise the behavior is undefined, but may exhibit less
 *     contention. Note: the current Ascend implementation does not read this
 *     attribute (the update is not locked); passing True and False yields the
 *     same numerical result. The attribute is kept for interface
 *     compatibility.
 *
 *@par Outputs:
 * var: A mutable tensor. Has the same type as input "var". The output port
 *  has the same name as the input port, so the output memory is aliased to
 *  the input "var" memory (GE inplace convention): after the call, the input
 *  "var" holds the updated result.
 *
 *@par Supported products:
 *  The SoC forms registered and packaged for this operator in this repository
 *  are ascend950, ascend350 and ascend960dt (kernel directory arch35, see the
 *  AddConfig registrations in op_host/apply_gradient_descent_def.cpp); only
 *  ascend950 maps to the Ascend 950PR&950DT series products. Support for the
 *  Atlas A2 series products is delivered by the experimental directory
 *  (ascend910b) of this repository. Product series not marked as supported in
 *  README.md are outside the delivery scope of this repository.
 *
 *@par Dynamic shape:
 *  The dynamic dimension marker -1 (unknown dimension length) and the dynamic
 *  rank marker -2 (unknown rank) are supported. After the shapes are
 *  concretized at execution time, all constraints above still apply.
 *
 *@par Error codes:
 *  Constraint violations are rejected at the tiling (graph compilation)
 *  stage with the following defined error codes:
 *  - EZ0019: the dtype of "var" is outside the float32/float16/bfloat16
 *    support domain (tiling stage).
 *  - EZ0021: the dtype of "alpha" or "delta" differs from "var" (tiling
 *    stage).
 *  - EZ0020: the dtype of output "var" differs from input "var" (tiling
 *    stage).
 *  - EZ0010: the shapes of "var", "delta" and output "var" are not the same
 *    (tiling stage).
 *  - EZ9999: invalid inputs rejected by the shared ElewiseTiling (e.g. the
 *    alpha shape does not match the output shape) or tiling failure (tiling
 *    stage).
 *  - E80001: a required input/output is missing (graph compilation).
 *  - E80012: the input rank is outside [0, 8] (graph compilation).
 *  For failure scenarios not listed above, no public error code is defined;
 *  refer to the GE runtime log (plog) or GEGetErrorMsgV2 for details.
 *
 *@par Third-party framework compatibility
 *Compatible with the TensorFlow operator ApplyGradientDescent.
 *
 */
REG_OP(ApplyGradientDescent)
    .INPUT(var, TensorType::NumberType())
    .INPUT(alpha, TensorType::NumberType())
    .INPUT(delta, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyGradientDescent)
} // namespace ge

#endif // OPS_OPTIM_APPLY_GRADIENT_DESCENT_GRAPH_PLUGIN_PROTO_H_
