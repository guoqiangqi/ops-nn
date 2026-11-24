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
 * \file hadamard_dynamic_quant_v3_proto.h
 * \brief
 */
#ifndef OPS_HADAMARD_DYNAMIC_QUANT_V3_PROTO_H_
#define OPS_HADAMARD_DYNAMIC_QUANT_V3_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Performs Hadamard transformation on the input tensor x using the sign matrix sign_h,
* followed by per-group dynamic MX quantization. \n
*
* @par Inputs:
* @li x: A tensor. Input data for transformation and quantization.
* Must be bfloat16. The format supports ND.
* @li sign_h: A tensor. Hadamard sign matrix. Must be bfloat16. Has the same type as input "x".
* The format supports ND. Its data layout is ND or NZ, which is interpreted by "is_sign_h_nz". \n
*
* @par Outputs:
* @li y: Destination tensor. Its type is float8_e4m3fn or float4_e2m1. The shape is [M, N]. \n
* @li scale: MX scale tensor of type float8_e8m0. The shape is [*, ceilDiv(N,64), 2]. \n
*
* @par Attributes:
* @li block_size: An optional int. Specifies the Hadamard block size, which is the side length of sign_h.
* Defaults to 128. \n
* @li dst_type: An optional int. Specifies the output data type of y, which selects
* mxfp4 or mxfp8 quantization. Defaults to DT_FLOAT8_E4M3FN. \n
* @li is_sign_h_nz: An optional bool. Specifies whether the data of sign_h is NZ. Defaults to true. \n

* @par Constraints:
* Ascend 950PR&950DT products support per-group dynamic MX quantization:
* - x is 1-D to 7-D, with the last dimension being N.
* - sign_h shape is [block_size, block_size] or [blockNum, block_size, block_size],
* where blockNum = N / block_size, and N must be divisible by block_size.
* - x and sign_h must have the same data type.
* - block_size must be one of {32, 64, 128}. \n

* | x        | sign_h   | y              | scale       |
* |----------|----------|----------------|-------------|
* | BF16     | BF16     | FLOAT4_E2M1    | FLOAT8_E8M0 |
* | BF16     | BF16     | FLOAT8_E4M3FN  | FLOAT8_E8M0 |
*/
REG_OP(HadamardDynamicQuantV3)
    .INPUT(x, TensorType({DT_BF16}))
    .INPUT(sign_h, TensorType({DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT8_E4M3FN}))
    .OUTPUT(scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(block_size, Int, 128)
    .ATTR(dst_type, Int, DT_FLOAT8_E4M3FN)
    .ATTR(is_sign_h_nz, Bool, true)
    .OP_END_FACTORY_REG(HadamardDynamicQuantV3)
} // namespace ge

#endif // OPS_HADAMARD_DYNAMIC_QUANT_V3_PROTO_H_
