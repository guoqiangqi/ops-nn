/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef FUSED_LINEAR_SILU_PROTO_H_
#define FUSED_LINEAR_SILU_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

REG_OP(FusedLinearSilu)
    .INPUT(x, TensorType({DT_BF16}))
    .INPUT(weight, TensorType({DT_BF16}))
    .INPUT(bias, TensorType({DT_BF16}))
    .OUTPUT(y, TensorType({DT_BF16}))
    .OP_END_FACTORY_REG(FusedLinearSilu)

} // namespace ge

#endif // FUSED_LINEAR_SILU_PROTO_H_
