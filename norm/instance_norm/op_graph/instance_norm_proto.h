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
 * \file instance_norm_proto.h
 * \brief
 */
#ifndef OPS_NORM_INSTANCE_NORM_PROTO_H_
#define OPS_NORM_INSTANCE_NORM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Instance normalization (also known as batch norm) is a method used to
* make training of artificial neural networks faster and more stable
* through normalization of the layers' inputs by re-centering and re-scaling.

* @par Inputs:
* @li x: A 4D/5D tensor of type float16/bfloat16/float32, with format NCHW/NHWC/NCDHW/NDHWC. describing the feature_map.
* @li gamma: A 1D tensor with the shape is same as dim C of input x, support dtypes are related to input x dtype,
* the following combinations are supported: [x: float16, gamma: float16/float32], [x: bfloat16, gamma:
bfloat16/float32], [x: float32, gamma: float32].
* describing the gamma.
* @li beta: A 1D tensor of the same dtype and shape as input gamma, describing the bias. \n

* @par Attributes:
* @li data_format: An optional String, the value used for the data type of x and y. Defaults to "NDHWC".
* @li epsilon: An optional float32, small value added to variance to avoid dividing by zero. Defaults to "1e-6". \n

* @par Outputs:
* @li y: A 4D/5D tensor of the same dtype, shape and format as input x, describing the result.
* @li mean: A 1D tensor of the same dtype and shape as x, describing the mean.
* @li variance: A 1D tensor of the same dtype and shape as x, describing the var.
*/

REG_OP(InstanceNorm)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(gamma, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(beta, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(mean, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(variance, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .ATTR(data_format, String, "NDHWC")
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(InstanceNorm)
} // namespace ge

#endif // OPS_NORM_INSTANCE_NORM_PROTO_H_