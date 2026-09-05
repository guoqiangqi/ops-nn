/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_proto.h
 * \brief GE IR contract of INTrainingUpdateGradGammaBeta: the second (reduce-over-N) stage of the
 *        InstanceNorm training backward. Both outputs keep the input shape with dim0 set to 1.
 */

#ifndef OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_
#define OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief The second (reduce-over-N) stage of InstanceNorm training backward: sums the per-(N, C)
* partial gradients produced by INTrainingUpdateGrad along the batch dim (dim0, keepdims).

* @par Inputs:
* Two inputs, including:
* @li res_gamma: A 4D tensor of type float32,  format [NCHW, NHWC].
* @li res_beta: A 4D tensor of type float32, format [NCHW, NHWC]. \n

* @par Outputs:
* @li pd_gamma: A 4D tensor of type float32, format [NCHW, NHWC].
* @li pd_beta: A 4D tensor of type float32, format [NCHW, NHWC]. \n

*/
#ifndef OPS_PROTO_DEF_INTRAININGUPDATEGRADGAMMABETA
#define OPS_PROTO_DEF_INTRAININGUPDATEGRADGAMMABETA
REG_OP(INTrainingUpdateGradGammaBeta)
    .INPUT(res_gamma, TensorType({DT_FLOAT}))
    .INPUT(res_beta, TensorType({DT_FLOAT}))
    .OUTPUT(pd_gamma, TensorType({DT_FLOAT}))
    .OUTPUT(pd_beta, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateGradGammaBeta)
#endif // OPS_PROTO_DEF_INTRAININGUPDATEGRADGAMMABETA
} // namespace ge

#endif // OPS_NORM_IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_PROTO_H_
