/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_SIGMOID_GRAD_H_
#define OPS_OP_PROTO_INC_SIGMOID_GRAD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Computes the gradient of the sigmoid function.
 * 
 * @par Inputs:
 * Two inputs, including:
 * @li grad_output: A Tensor. Gradient of loss w.r.t. sigmoid output.
 *     Must be one of the following types: float32, float16, bfloat16.
 * @li output: A Tensor. Forward sigmoid output.
 *     Must be one of the following types: float32, float16, bfloat16.
 * 
 * @par Outputs:
 * grad_input: A Tensor. Gradient of loss w.r.t. sigmoid input.
 *     Must be one of the following types: float32, float16, bfloat16.
 * 
 * @par Formula:
 * grad_input = grad_output * output * (1 - output)
 * 
 * @par Third-party framework compatibility:
 * Compatible with PyTorch operator SigmoidBackward.
 */
REG_OP(SigmoidGrad)
    .INPUT(grad_output, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(output, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(grad_input, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(SigmoidGrad)

} // namespace ge

#endif // OPS_OP_PROTO_INC_SIGMOID_GRAD_H_
