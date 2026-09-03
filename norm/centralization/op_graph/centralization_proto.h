/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_PROTO_H_
#define OPS_NORM_CENTRALIZATION_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes x minus the mean of x over axes.
 *
 * x and y are ND tensors of FLOAT or FLOAT16 with identical shape and dtype.
 * axes is a list of unique dimensions; negative dimensions are accepted.
 * If axes is omitted or empty, the last dimension is reduced.
 */
REG_OP(Centralization)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(axes, ListInt, {-1})
    .OP_END_FACTORY_REG(Centralization)
} // namespace ge
#endif
