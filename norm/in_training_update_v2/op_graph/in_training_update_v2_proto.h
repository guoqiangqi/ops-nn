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
 * \file in_training_update_v2_proto.h
 * \brief INTrainingUpdateV2 GE IR prototype.
 *        输入顺序、optional 标记、属性类型与默认值必须与 canndev 公共原型
 *        canndev/ops/built-in/op_proto/inc/reduce_ops.h 中 REG_OP(INTrainingUpdateV2)
 *        逐项一致（7 输入、2 属性、3 输出）；仅补齐 spec 支持的 5D 格式说明。
 */
#ifndef OPS_NORM_IN_TRAINING_UPDATE_V2_PROTO_H_
#define OPS_NORM_IN_TRAINING_UPDATE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief InstanceNorm training-forward update stage, paired with INTrainingReduceV2.
* Consumes the pre-reduced sum / square_sum, computes current mean and biased variance
* (no re-reduction over x), normalizes x, optionally applies gamma/beta affine and
* optionally updates running statistics from explicit mean/variance inputs.

* @par Inputs:
* Seven inputs, including:
* @li x: A 4D/5D tensor of type float16 or float32, format NCHW/NHWC (4D) or
*        NCDHW/NDHWC (5D). Every dimension must be positive.
* @li sum: A tensor of type float32, shape T(F) (N/C kept, spatial axes 1).
* @li square_sum: A tensor of type float32, same shape as sum.
* @li gamma: Optional tensor of type float32, shape A(F,B), B in {1, N}.
* @li beta: Optional tensor of type float32, same pair rule as gamma.
* @li mean: Optional tensor of type float32, shape T(F).
* @li variance: Optional tensor of type float32, shape T(F).

* @par Attributes:
* @li momentum: A optional float32, specifying the momentum to update mean and var. default to 0.1.
* @li epsilon: A optional float32, specifying the small value added to variance to avoid dividing by zero. default to
0.00001. \n

* @par Outputs:
* Three outputs
* @li y: A tensor of type float16 or float32 (same as x), for normalized "x".
* @li batch_mean: A tensor of type float32, for the updated mean, shape T(F).
* @li batch_variance: A tensor of type float32, for the updated variance, shape T(F). \n

* @attention Constraints:
* This operator is a InstanceNorm fusion operator for updating the moving averages for training.
* This operator is used in conjunction with INTrainingReduceV2.
*/
#ifndef OPS_PROTO_DEF_INTRAININGUPDATEV2
#define OPS_PROTO_DEF_INTRAININGUPDATEV2
REG_OP(INTrainingUpdateV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(sum, TensorType({DT_FLOAT}))
    .INPUT(square_sum, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(gamma, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(beta, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(mean, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(variance, TensorType({DT_FLOAT}))
    .ATTR(momentum, Float, 0.1)
    .ATTR(epsilon, Float, 0.00001)
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(batch_mean, TensorType({DT_FLOAT}))
    .OUTPUT(batch_variance, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateV2)
#endif // OPS_PROTO_DEF_INTRAININGUPDATEV2
} // namespace ge

#endif // OPS_NORM_IN_TRAINING_UPDATE_V2_PROTO_H_
