/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hard_swish_proto.h
 * \brief
*/
#ifndef OPS_OP_PROTO_INC_HARD_SWISH_H_
#define OPS_OP_PROTO_INC_HARD_SWISH_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Return x * max(0, min(1, (x + 3)/6)).
 * @par Inputs:
 * One input, including:
 *  @li x: A 4D Tensor in NCHW or NHWC format. Must be one of the following types: float32, float16, bfloat16. \n
 
 * @par Outputs:
 * y: A 4D Tensor in NCHW or NHWC format . Must be one of the following types: float32, float16, bfloat16.
 * @par Third-party framework compatibility
 * Compatible with the TensorFlow operator HardSwish.
 */
REG_OP(HardSwish)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16,ge::DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16,ge::DT_BF16}))
    .OP_END_FACTORY_REG(HardSwish)

} // namespace ge

#endif // OPS_OP_PROTO_INC_HARD_SWISH_H_