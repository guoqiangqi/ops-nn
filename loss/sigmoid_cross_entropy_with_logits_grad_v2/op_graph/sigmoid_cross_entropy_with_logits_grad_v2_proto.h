/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_v2_proto.h
 * \brief
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_PROTO_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_PROTO_H
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Performs the backpropagation of SigmoidCrossEntropyWithLogits for training scenarios .

* @par Inputs:
* Five inputs, including:
* @li predict: A Tensor of type bfloat16, float16 or float32, specifying a predictive value.
* @li target: A Tensor of type bfloat16, float16 or float32, indicating a tag.
* @li dout: A Tensor of type bfloat16, float16 or float32, specifying the backpropagation gradient.
* @li weight: An optional Tensor of type bfloat16, float16 or float32, specifying the weight.
* @li pos_weight: An optional Tensor of type bfloat16, float16 or float32, specifying the positive weight.

* @par Attributes:
* reduction: A character string from "none", "mean", and "sum", specifying the gradient output mode. Defaults to "mean" . \n

* @par Outputs:
* gradient: A Tensor of type bfloat16, float16 or float32, specifying the computed gradient . \n

* @par Third-party framework compatibility
* Compatible with PyTorch operator BCEWithLogitsLossBackward.
*/
REG_OP(SigmoidCrossEntropyWithLogitsGradV2)
    .INPUT(predict, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(target, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(dout, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(pos_weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(gradient, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(reduction, String, "mean")
    .OP_END_FACTORY_REG(SigmoidCrossEntropyWithLogitsGradV2)
} // namespace ge
#endif
