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
 * \file renorm_proto.h
 * \brief
 */
#ifndef RENORM_PROTO_H
#define RENORM_PROTO_H
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Renorm operator interface implementation.

* @par Inputs
*  x: A tensor. The tensor whose p-norm is computed. The rank of x ranges from 2 to 8.
*  Support dtype: [float16, float32, bfloat16], support format: [ND].

* @par Attributes
* @li p: A required attribute, the type is float. The power for the norm calculation.
* Must be greater than or equal to 0. No default value.
* @li dim: A required attribute, the type is int. The dimension to normalize over.
* Ranges from -N to N-1, where N is the rank of input x. No default value.
* @li maxnorm: A required attribute, the type is float. The maximum norm value.
* Must be greater than or equal to 0. No default value.

* @par Outputs
*  y: A tensor. The scaled result tensor. Support dtype: [float16, float32, bfloat16], support format: [ND].
*  Has the same type and shape as input x.
*/
#ifndef OPS_PROTO_DEF_RENORM
#define OPS_PROTO_DEF_RENORM
REG_OP(Renorm)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(p, Float)
    .REQUIRED_ATTR(dim, Int)
    .REQUIRED_ATTR(maxnorm, Float)
    .OP_END_FACTORY_REG(Renorm)
#endif // OPS_PROTO_DEF_RENORM
} // namespace ge
#endif // RENORM_PROTO_H
