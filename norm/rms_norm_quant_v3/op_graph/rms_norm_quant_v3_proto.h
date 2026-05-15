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
 * \file rms_norm_quant_v3_proto.h
 * \brief
 */
#ifndef OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_
#define OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief RmsNormQuantV3 operator interface implementation.
* Extends RmsNormQuantV2 with optional rstd output.
*
* @par Inputs
* @li x: A tensor. Support dtype: float32/float16/bfloat16, support format: ND.
* @li gamma: A tensor. Support dtype: float32/float16/bfloat16, support format: ND.
* @li scales1: A tensor. Support dtype: float32/float16/bfloat16, support format: ND.
* @li scales2: An optional input tensor. Support dtype: float32/float16/bfloat16, support format: ND.
* @li zero_points1: An optional input tensor. Support dtype: int32/int8/float32/float16/bfloat16, support format: ND.
* @li zero_points2: An optional input tensor. Support dtype: int32/int8/float32/float16/bfloat16, support format: ND.
* @li beta: An optional input tensor. Support dtype: float32/float16/bfloat16, support format: ND.
*
* @par Attributes
* @li epsilon: An optional float. Defaults to 1e-6.
* @li div_mode: An optional bool. Defaults to true.
* @li dst_type: An optional int32. Defaults to DT_INT8.
* @li output_rstd: An optional bool. When true, output rstd. Defaults to false.
*
* @par Outputs
* @li y1: A tensor. Support dtype: int8/int4/hifloat8/float8e5m2/float8e4m3fn, support format: ND.
* @li y2: A tensor. Support dtype: int8/int4/hifloat8/float8e5m2/float8e4m3fn, support format: ND.
* @li rstd: A tensor. Support dtype: float32, support format: ND.
*/

REG_OP(RmsNormQuantV3)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(scales1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(scales2, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(zero_points1, TensorType({DT_INT32, DT_INT8, DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(zero_points2, TensorType({DT_INT32, DT_INT8, DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(beta, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y1, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FP8_E5M2, DT_FP8_E4M3FN}))
    .OUTPUT(y2, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FP8_E5M2, DT_FP8_E4M3FN}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6f)
    .ATTR(div_mode, Bool, true)
    .ATTR(dst_type, Int, DT_INT8)
    .ATTR(output_rstd, Bool, false)
    .OP_END_FACTORY_REG(RmsNormQuantV3)
} // namespace ge

#endif // OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_
