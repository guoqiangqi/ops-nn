/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file softplus_v2_grad_proto.h
 * \brief SoftplusV2Grad 算子图模式 proto 定义
 */

#ifndef SOFTPLUS_V2_GRAD_PROTO_H_
#define SOFTPLUS_V2_GRAD_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief SoftplusV2Grad: Broadcast 反向梯度算子
 *
 * gradInput = gradOutput * sigmoid(beta * self)  when beta*self <= threshold
 * gradInput = gradOutput                          when beta*self >  threshold
 *
 * @par Inputs:
 * gradOutput: An ND tensor. Support 1D~8D.
 *             Must be one of: float32, float16, bfloat16.
 * self: An ND tensor. Support 1D~8D.
 *       Must be same dtype as gradOutput.
 *       Shape must be broadcast-compatible with gradOutput.
 *
 * @par Attributes:
 * @li beta: An optional float32. Controls softplus steepness. Defaults to 1.0.
 * @li threshold: An optional float32. Numerical stability threshold.
 *     When beta*self > threshold, gradient defaults to 1.0. Defaults to 20.0.
 *
 * @par Outputs:
 * gradInput: broadcast(gradOutput.shape, self.shape).
 *            Same dtype as gradOutput.
 *
 * @par Third-party framework compatibility
 * @li Compatible with PyTorch's F.softplus(x, beta, threshold).backward()
 */
REG_OP(SoftplusV2Grad)
    .INPUT(gradOutput, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(self, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(gradInput, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(beta, Float, 1.0)
    .ATTR(threshold, Float, 20.0)
    .OP_END_FACTORY_REG(SoftplusV2Grad)

} // namespace ge
#endif // SOFTPLUS_V2_GRAD_PROTO_H_
