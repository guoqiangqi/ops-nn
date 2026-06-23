/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software ... CANN Open Software License Agreement Version 2.0 (the "License")
 */
#ifndef OPS_OP_PROTO_INC_GATHER_ELEMENTS_V2_H_
#define OPS_OP_PROTO_INC_GATHER_ELEMENTS_V2_H_
#include "graph/operator_reg.h"
#include "graph/types.h"
namespace ge {
REG_OP(GatherElementsV2)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .INPUT(index, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .ATTR(dim, Int, 0)
    .OP_END_FACTORY_REG(GatherElementsV2)
} // namespace ge
#endif // OPS_OP_PROTO_INC_GATHER_ELEMENTS_V2_H_
