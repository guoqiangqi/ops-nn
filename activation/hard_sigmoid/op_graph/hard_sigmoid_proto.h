/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hard_sigmoid_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_HARDSIGMOID_H_
#define OPS_OP_PROTO_INC_HARDSIGMOID_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Applies the hard sigmoid activation function element-wise.
 *@par Inputs:
 *One input, including:
 * @li input_x: A Tensor of any shape. Must be one of the following types: float32, float16, int32, bfloat16. \n

 *@par Attributes:
 * @li alpha: A Float attribute. The slope of the linear part. Default value is 0.16666666 (1/6).
 * @li beta: A Float attribute. The offset of the linear part. Default value is 0.5. \n

 *@par Outputs:
 *output_y: A Tensor with same shape as input_x. Must be one of the following types: float32, float16, bfloat16.
 *@par Third-party framework compatibility
 *Compatible with the PyTorch operator HardSigmoid.
 */
REG_OP(HardSigmoid)
    .INPUT(input_x, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .OUTPUT(output_y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(alpha, Float, 0.16666666)
    .ATTR(beta, Float, 0.5)
    .OP_END_FACTORY_REG(HardSigmoid)

} // namespace ge

#endif // OPS_OP_PROTO_INC_HARDSIGMOID_H_
