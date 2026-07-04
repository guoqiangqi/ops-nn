/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_DEQUANTIZE_PROTO_H_
#define OPS_BUILT_IN_OP_PROTO_INC_DEQUANTIZE_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Dequantize the input tensor from integer to float. \n
 *
 * @par Inputs:
 * @li x: A required tensor of type int8, uint8 or int32, specifying the quantized input.
 * @li min_range: A required tensor of type float32, specifying the minimum quantization range.
 * @li max_range: A required tensor of type float32, specifying the maximum quantization range. \n
 *
 * @par Attributes:
 * @li mode: A required string from "MIN_COMBINED", "MIN_FIRST", "SCALED", specifying the dequantization mode. \n
 *
 * @par Outputs:
 * y: A required tensor of type float32, shape should be the same with input x. \n
 */
REG_OP(Dequantize)
    .INPUT(x, TensorType(DT_QINT8, DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16))
    .INPUT(min_range, TensorType{DT_FLOAT})
    .INPUT(max_range, TensorType{DT_FLOAT})
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(mode, String, "MIN_COMBINED")
    .OP_END_FACTORY_REG(Dequantize)

} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_DEQUANTIZE_PROTO_H_
