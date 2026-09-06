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
 * \file in_training_update_grad_gamma_beta_proto.h
 * \brief Graph IR declaration of INTrainingUpdateGradGammaBeta.
 */

#ifndef OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_
#define OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Reduces the per-instance InstanceNorm gamma and beta gradients over the first dimension.

 * @par Inputs:
 * @li res_gamma: A 4-D float32 NCHW or NHWC tensor. Every dimension must be positive at execution time.
 * @li res_beta: A 4-D float32 tensor with the same shape and format as res_gamma.

 * @par Outputs:
 * @li pd_gamma: A float32 tensor containing the sum of res_gamma along axis 0 with keepdims enabled. Its
 * shape equals the input shape with dimension 0 set to 1, and its format equals the input format.
 * @li pd_beta: A float32 tensor containing the sum of res_beta along axis 0 with keepdims enabled. Its
 * shape and format are the same as pd_gamma.

 * @par Attributes:
 * None.

 * @par Constraints:
 * @li The two inputs must have identical shapes and formats. All four input and output tensors must use the
 * same format.
 * @li Dynamic rank and dynamic dimensions are accepted during graph compilation. Before execution, the input
 * shapes must be materialized as identical 4-D shapes with every dimension greater than 0.
 */
#ifndef OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
#define OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
REG_OP(INTrainingUpdateGradGammaBeta)
    .INPUT(res_gamma, TensorType({DT_FLOAT}))
    .INPUT(res_beta, TensorType({DT_FLOAT}))
    .OUTPUT(pd_gamma, TensorType({DT_FLOAT}))
    .OUTPUT(pd_beta, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateGradGammaBeta)
#endif // OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
} // namespace ge

#endif // OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_
