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
 * \file soft_shrink_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_SOFTSHRINK_H_
#define OPS_OP_PROTO_INC_SOFTSHRINK_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Applies the soft shrinkage function element-wise.
 *@par Inputs:
 *One input, including:
 * @li input_x: A Tensor. Must be one of the following types: float16, float32, bfloat16.

 *@par Attributes:
 * @li lambd: A float scalar, the threshold value. Default is 0.5. Must be >= 0.

 *@par Outputs:
 *output_y: A Tensor. Has the same type and shape as input_x.
 *@par Third-party framework compatibility
 *Compatible with the PyTorch operator SoftShrink.
 */
REG_OP(SoftShrink)
    .INPUT(input_x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(output_y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(lambd, Float, 0.5)
    .OP_END_FACTORY_REG(SoftShrink)

} // namespace ge

#endif // OPS_OP_PROTO_INC_SOFTSHRINK_H_
