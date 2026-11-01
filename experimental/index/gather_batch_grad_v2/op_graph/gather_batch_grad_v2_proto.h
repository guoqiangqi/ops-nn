/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gather_batch_grad_v2_proto.h
 * \brief proto of gather_batch_grad_v2 operator
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_NN_GATHER_BATCH_GRAD_V2_H_
#define OPS_BUILT_IN_OP_PROTO_INC_NN_GATHER_BATCH_GRAD_V2_H_

#include "graph/operator_reg.h"

namespace ge {
/**
    * @brief out = scatter-add grad by index (surrogate: x*y+z) \n

    * @par Inputs:
    * x: A tensor of type float, float16 or bfloat16. Shape support 1D ~ 8D. The format must be ND.

    * @par Outputs:
    * out: A tensor has the same type and format as "x". \n
    */
REG_OP(GatherBatchGradV2)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(z, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(out, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(GatherBatchGradV2)

} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_NN_GATHER_BATCH_GRAD_V2_H_
