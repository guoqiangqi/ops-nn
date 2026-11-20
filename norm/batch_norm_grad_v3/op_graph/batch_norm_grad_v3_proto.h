/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm_grad_v3_proto.h
 * \brief
 */
#ifndef OPS_BATCH_NORM_GRAD_V3_PROTO_H_
#define OPS_BATCH_NORM_GRAD_V3_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Computes the gradients for batch normalization. Training uses saved forward statistics, and inference uses
 * running statistics.
 *
 * @par Inputs:
 * @li dy: Upstream gradient, of type float16/bfloat16/float32.
 * @li x: Forward input, with the same shape, format, and data type as dy.
 * dy and x support NCHW and NCDHW on Atlas A2 and Atlas A3, and NCHW, NHWC, NCDHW, and NDHWC on Ascend 950PR,
 * Ascend 950DT, and Ascend 960DT. The channel axis is the last dimension in NHWC and NDHWC and the second
 * dimension in NCHW and NCDHW.
 * @li weight: Per-channel scale, of type float16/bfloat16/float32 and format ND.
 * @li running_mean: Running mean, of type float16/bfloat16/float32 and format ND.
 * @li running_var: Running variance, of type float16/bfloat16/float32 and format ND.
 * @li save_mean: Saved mean, of type float32 and format ND.
 * @li save_rstd: Saved statistic, of type float32 and format ND. Pass the saved variance on Atlas A2 and Atlas A3
 * and the saved reciprocal standard deviation on Ascend 950PR, Ascend 950DT, and Ascend 960DT.
 * Each per-channel input has shape [C], where C is the channel count.
 *
 * @par Attributes:
 * @li is_training: Optional bool, true for training and false for inference. Default: true.
 * @li epsilon: Optional float32, added to the variance when computing its reciprocal standard deviation.
 * Default: 1e-5.
 * @li output_mask: Optional ListBool of length 3, ordered as dx, dweight, dbias. Default: {true, true, true}.
 * Use the default on Atlas A2 and Atlas A3. Ascend 950PR, Ascend 950DT, and Ascend 960DT support output masking.
 *
 * @par Outputs:
 * @li dx: Input gradient, with the same shape, format, and data type as dy.
 * @li dweight: Scale gradient, in ND format with the shape and data type inferred from weight.
 * @li dbias: Bias gradient, in ND format with the shape and data type inferred from weight.
 * On Ascend 950PR, Ascend 950DT, and Ascend 960DT, the inference kernel computes only dx.
 * For empty inference input, shape inference sets dweight and dbias to shape [0].
 * On these products, training with C > 0 and an empty reduction produces empty dx and sets enabled dweight and
 * dbias outputs to zero while retaining shape [C]. Disabled outputs are not written.
 */

REG_OP(BatchNormGradV3)
    .INPUT(dy, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(running_mean, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(running_var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(save_mean, TensorType({DT_FLOAT}))
    .INPUT(save_rstd, TensorType({DT_FLOAT}))
    .OUTPUT(dx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dweight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dbias, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(is_training, Bool, true)
    .ATTR(epsilon, Float, 1e-5)
    .ATTR(output_mask, ListBool, {true, true, true})
    .OP_END_FACTORY_REG(BatchNormGradV3)

} // namespace ge
#endif // OPS_BATCH_NORM_GRAD_V3_PROTO_H_
