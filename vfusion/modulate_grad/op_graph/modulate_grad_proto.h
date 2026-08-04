/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_MODULATE_GRAD_H_
#define OPS_OP_PROTO_INC_MODULATE_GRAD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief ModulateGrad: backward of Modulate (output = input * (1 + scale) + shift).
 *
 * @par Inputs:
 * @li grad_Output: An ND Tensor of type float16, bfloat16 or float32. Grad of output.
 * @li Input: An ND Tensor of type float16, bfloat16 or float32. Forward input.
 * @li Scale: An optional ND Tensor, same dtype as grad_Output. Forward scale.
 * @li Shift: An optional ND Tensor, same dtype as grad_Output. Forward shift.
 *
 * @par Outputs:
 * @li grad_input: An ND Tensor, same dtype as grad_Output. Grad of Input.
 * @li grad_scale: An optional ND Tensor, same dtype as grad_Output. Grad of Scale.
 * @li grad_shift: An optional ND Tensor, same dtype as grad_Output. Grad of Shift.
 */
REG_OP(ModulateGrad)
    .INPUT(grad_Output, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(Input, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(Scale, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(Shift, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(grad_input, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(grad_scale, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(grad_shift, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OP_END_FACTORY_REG(ModulateGrad)

} // namespace ge

#endif // OPS_OP_PROTO_INC_MODULATE_GRAD_H_
