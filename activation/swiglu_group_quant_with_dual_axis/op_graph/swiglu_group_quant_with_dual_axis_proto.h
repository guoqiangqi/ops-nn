/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_PROTO_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Fuses clipped SwiGLU with ordinary and grouped MX quantization.
 *
 * group_index is an optional one-dimensional INT64 cumsum vector. It only
 * defines route-2 group boundaries; SwiGLU and route 1 always process all rows.
 * When present, endpoints are non-negative and non-decreasing, and the final
 * endpoint is T. Repeated endpoints represent empty groups.
 * y_origin is optional. When output_origin is true, it contains the clipped
 * SwiGLU activation before applying weight and has shape [T, H].
 */
REG_OP(SwigluGroupQuantWithDualAxis)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(scale, TensorType({DT_FLOAT}))
    .OUTPUT(y1, TensorType({DT_FLOAT8_E4M3FN}))
    .OUTPUT(mx_scale1, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(y2, TensorType({DT_FLOAT8_E4M3FN}))
    .OUTPUT(mx_scale2, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(y_origin, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(dst_type, Int, DT_FLOAT8_E4M3FN)
    .ATTR(quant_mode, Int, 5)
    .ATTR(block_size, Int, 32)
    .ATTR(round_scale, Bool, true)
    .ATTR(clamp_limit, Float, -1.0f)
    .ATTR(dst_type_max, Float, 15.0f)
    .ATTR(output_origin, Bool, false)
    .ATTR(dim, Int, -1)
    .ATTR(alpha, Float, 1.702f)
    .ATTR(bias, Float, 1.0f)
    .ATTR(interleaved, Bool, false)
    .OP_END_FACTORY_REG(SwigluGroupQuantWithDualAxis)
} // namespace ge

#endif
