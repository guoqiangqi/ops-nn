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
 * @li res_gamma: A 4-D float32 NCHW or NHWC tensor.
 * @li res_beta: A float32 tensor with the same shape and format as res_gamma.

 * @par Outputs:
 * @li pd_gamma: The sum of res_gamma along axis 0 with keepdims enabled.
 * @li pd_beta: The sum of res_beta along axis 0 with keepdims enabled.
 */
#ifndef OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
#define OPS_PROTO_DEF_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
REG_OP(INTrainingUpdateGradGammaBeta)
    .INPUT(res_gamma, TensorType({DT_FLOAT}))
    .INPUT(res_beta, TensorType({DT_FLOAT}))
    .OUTPUT(pd_gamma, TensorType({DT_FLOAT}))
    .OUTPUT(pd_beta, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateGradGammaBeta)
#endif
} // namespace ge

#endif // OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_
