/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mish_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_MISH_H_
#define OPS_OP_PROTO_INC_MISH_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns Mish(x).
*@par Inputs:
*One input, including:
* @li x: A ND Tensor. Must be one of the following types: float32/float16. \n

*@par Outputs:
*y: A ND Tensor. Must be one of the following types: float32/float16.
*@par Third-party framework compatibility
*/
REG_OP(MISH)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OP_END_FACTORY_REG(MISH)

} // namespace ge

#endif // OPS_OP_PROTO_INC_MISH_H_
