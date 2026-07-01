/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef OP_PROTO_MAX_POOL3D_PROTO_H_
#define OP_PROTO_MAX_POOL3D_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Performs three-dimensional max pooling.
 *
 * @par Inputs:
 * x: A rank-5 ND tensor of type float32, float16, or bfloat16.
 *
 * @par Outputs:
 * y: A rank-5 tensor with the same data type as x.
 */
REG_OP(MaxPool3d)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .REQUIRED_ATTR(ksize, ListInt)
    .REQUIRED_ATTR(strides, ListInt)
    .REQUIRED_ATTR(padding, String)
    .ATTR(pads, ListInt, {0, 0, 0, 0, 0, 0})
    .ATTR(dilation, ListInt, {1, 1, 1, 1, 1})
    .ATTR(ceil_mode, Int, 0)
    .ATTR(data_format, String, "NDHWC")
    .OP_END_FACTORY_REG(MaxPool3d);
}  // namespace ge

#endif  // OP_PROTO_MAX_POOL3D_PROTO_H_
