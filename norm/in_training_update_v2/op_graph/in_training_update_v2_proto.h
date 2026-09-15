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
 * \brief Graph IR operator prototype for INTrainingUpdateV2 (instance-norm training-forward update).
 *
 * The operator type is registered as `INTrainingUpdateV2`, matching the public canndev IR.
 * The port/attribute names, order, dtypes and defaults are transcribed verbatim from
 * design/Interface.md「## OpDef 代码片段」and the canndev official IR.
 *
 *   Inputs : x / sum / square_sum (required), gamma / beta / mean / variance (OPTIONAL_INPUT)
 *   Outputs: y / batch_mean / batch_variance
 *   Attrs  : momentum (Float, 0.1), epsilon (Float, 0.00001)
 */
#ifndef IN_TRAINING_UPDATE_V2_PROTO_H
#define IN_TRAINING_UPDATE_V2_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief InstanceNorm training-forward update, paired with INTrainingReduceV2.
 * Rebuilds the per-(N, C) mean/variance from the raw sum / square_sum produced by
 * INTrainingReduceV2, normalizes x with an optional affine gamma/beta, and updates
 * the running statistics by momentum.
 *
 * @par Inputs:
 * Seven inputs:
 * @li x: Feature map. float16 or float32. 4D NCHW or 5D NCDHW (ND storage).
 * @li sum: Sigma(x) over the spatial axes, spatial axes reduced to 1. float32.
 * @li square_sum: Sigma(x^2) over the spatial axes, spatial axes reduced to 1. float32.
 * @li gamma: Optional affine scale, same shape as sum. float32.
 * @li beta: Optional affine bias, same shape as sum. float32.
 * @li mean: Optional running mean, same shape as sum. float32.
 * @li variance: Optional running variance, same shape as sum. float32.
 *
 * @par Outputs:
 * Three outputs:
 * @li y: Normalized (optionally affine) result; shape/dtype follow x.
 * @li batch_mean: Current batch mean, updated by momentum when mean/variance are given.
 * @li batch_variance: Current unbiased batch variance, updated likewise.
 *
 * @par Attributes:
 * @li momentum: Optional float, running-statistic update weight. Default: 0.1.
 * @li epsilon: Optional float, normalization denominator guard. Default: 0.00001.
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
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(batch_mean, TensorType({DT_FLOAT}))
    .OUTPUT(batch_variance, TensorType({DT_FLOAT}))
    .ATTR(momentum, Float, 0.1)
    .ATTR(epsilon, Float, 0.00001)
    .OP_END_FACTORY_REG(INTrainingUpdateV2)
#endif // OPS_PROTO_DEF_INTRAININGUPDATEV2
} // namespace ge

#endif // IN_TRAINING_UPDATE_V2_PROTO_H
