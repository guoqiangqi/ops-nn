/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_ACTIVATION_GLU_GRAD_GRAPH_PLUGIN_GLU_GRAD_PROTO_H_
#define OPS_ACTIVATION_GLU_GRAD_GRAPH_PLUGIN_GLU_GRAD_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief GLU backward gradient computation.
*
* @par Inputs:
* grad_out: Gradient output tensor. Must be one of the following types: float16, float32, bfloat16.
* self: Input tensor from forward pass. Must be one of the following types: float16, float32, bfloat16.
*
* @par Attributes:
* dim: the dimension will be chunked into halves, default to be -1, the dimension itself must be even.
*
* @par Outputs:
* out: A Tensor. Has the same type and shape as "self".
*/

REG_OP(GluGrad)
      .INPUT(grad_out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
      .INPUT(self, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
      .OUTPUT(out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
      .ATTR(dim, Int, -1)
      .OP_END_FACTORY_REG(GluGrad)

}

#endif
