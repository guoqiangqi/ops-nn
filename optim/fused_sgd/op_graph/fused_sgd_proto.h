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
 * \file fused_sgd_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_IS_FUSED_SGD_H_
#define OPS_OP_PROTO_INC_IS_FUSED_SGD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
* @brief A fusion operator for fused SGD with momentum.

* @par Inputs:
* Five inputs, including:
* @li params: A TensorList with ND format specifying parameters to be updated. Support float16, float32, bfloat16.
* @li grads: A TensorList with ND format specifying gradients. Support float16, float32, bfloat16.
* @li momentum_buffer_list: A TensorList with ND format specifying momentum buffer. Support float16, float32, bfloat16.
* @li grad_scale: A scalar Tensor specifying gradient scale factor. Support float32.
* @li found_inf: A scalar Tensor specifying if infinity found. Support float32. \n

* @par Attributes:
* @li weight_decay: A Float specifying weight decay coefficient. Optional and defaults to "0.0".
* @li momentum: A Float specifying momentum factor. Optional and defaults to "0.0".
* @li lr: A Float specifying learning rate. Optional and defaults to "0.01".
* @li dampening: A Float specifying dampening for momentum. Optional and defaults to "0.0".
* @li nesterov: A Bool enabling Nesterov momentum. Optional and defaults to "false".
* @li maximize: A Bool maximizing the objective with respect to params. Optional and defaults to "false".
* @li is_first_step: A Bool indicating if this is the first optimization step. Optional and defaults to "true".

* @par Outputs:
* Three outputs (TensorList, in-place), including:
* @li params: A TensorList specifying updated parameters. Must be one of the following types: float16, float32, bfloat16.
* @li grads: A TensorList specifying updated gradients. Must be one of the following types: float16, float32, bfloat16.
* @li momentum_buffer_list: A TensorList specifying updated momentum buffer. Must be one of the following types: float16, float32, bfloat16. \n

* @attention Constraints:
* @li params, grads and momentum_buffer_list are required to be of the same datatype and shape.
*/
REG_OP(FusedSgd)
    .DYNAMIC_INPUT(params, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DYNAMIC_INPUT(grads, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DYNAMIC_INPUT(momentum_buffer_list, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(grad_scale, TensorType({DT_FLOAT}))
    .INPUT(found_inf, TensorType({DT_FLOAT}))
    .DYNAMIC_OUTPUT(params, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DYNAMIC_OUTPUT(grads, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DYNAMIC_OUTPUT(momentum_buffer_list, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(weight_decay, Float, 0.0)
    .ATTR(momentum, Float, 0.0)
    .ATTR(lr, Float, 0.01)
    .ATTR(dampening, Float, 0.0)
    .ATTR(nesterov, Bool, false)
    .ATTR(maximize, Bool, false)
    .ATTR(is_first_step, Bool, true)
    .OP_END_FACTORY_REG(FusedSgd)

} // namespace ge

#endif // OPS_OP_PROTO_INC_IS_FUSED_SGD_H_