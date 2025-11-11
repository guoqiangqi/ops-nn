/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ada_layer_norm_proto.h
 * \brief
 */
#ifndef OPS_NORM_ADA_LAYER_NORM_PROTO_H_
#define OPS_NORM_ADA_LAYER_NORM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief AdaLayerNorm operator interface implementation
*  calculating: x, scale, shift
*  mean  = np.mean(x, reduce_axis, keepdims=True)
*  rstd = np.rsqrt(np.mean(np.power((x - mean),2), reduce_axis, keepdims=True) + epsilon))
*  y = ((x - mean) * rstd) * (1 + scale) + shift \n

*@par Inputs:
*Three inputs, including:
* @li x: A Tensor. Must be one of the following types: float16, float32, bfloat16.
* @li scale: A Tensor. Must be one of the following types: float16, float32, bfloat16.
* @li shift: A Tensor. Must be one of the following types: float16, float32, bfloat16. \n

*@par Attributes:
* @li epsilon: A optional attribute, the type is float32. Defaults to 1e-5 . \n

*@par Outputs:
*Four outputs, including:
* @li y: A Tensor. Must be one of the following types: float16, float32, bfloat16.
* @li ln_res: A Tensor. Must be one of the following types: float16, float32, bfloat16.
* @li mean: A Tensor. Must be one of the following types: float32.
* @li rstd: A Tensor. Must be one of the following types: float32. \n
*/
REG_OP(AdaLayerNorm)
    .INPUT(x, "T1")
    .INPUT(scale, "T1")
    .INPUT(shift, "T1")
    .OUTPUT(y, "T1")
    .OUTPUT(ln_res, "T1")
    .OUTPUT(mean, "T2")
    .OUTPUT(rstd, "T2")
    .ATTR(epsilon, Float, 0.00001f)
    .DATATYPE(T1, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .DATATYPE(T2, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(AdaLayerNorm)

} // namespace ge

#endif // OPS_NORM_ADA_LAYER_NORM_PROTO_H_