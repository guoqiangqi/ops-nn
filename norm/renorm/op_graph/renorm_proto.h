/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_RENORM_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_RENORM_OPS_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Returns a tensor where each sub-tensor of input along dimension dim
* is normalized such that the p-norm of the sub-tensor is below maxnorm.

* @par Inputs
* @li x: A Tensor. Support dtype: [float16, float32, bfloat16], support format: [ND].

* @par Attributes
* @li p: A required attribute, the type is float. The power for the norm calculation.
* @li dim: A required attribute, the type is int. The dimension to normalize over.
* @li maxnorm: A required attribute, the type is float. The maximum norm value.

* @par Outputs
* @li y: A Tensor. Support dtype: [float16, float32, bfloat16], support format: [ND].
* Has the same type and shape as input x.
*/
REG_OP(Renorm)
    .INPUT(x, ge::TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, ge::TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(p, Float)
    .REQUIRED_ATTR(dim, Int)
    .REQUIRED_ATTR(maxnorm, Float)
    .OP_END_FACTORY_REG(Renorm)
} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_RENORM_OPS_H_
