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
 * \file in_training_reduce_v2_proto.h
 * \brief
 */
#ifndef OPS_NORM_IN_TRAINING_REDUCE_V2_PROTO_H_
#define OPS_NORM_IN_TRAINING_REDUCE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief InstanceNorm training-forward spatial reduction, paired with INTrainingUpdateV2.
 * For each instance-channel (n, c), computes sum = Sigma x and square_sum = Sigma x^2
 * over H and W, retaining both spatial dimensions with size 1. These are raw sums
 * without division or affine transformation. Float16 inputs are promoted to float32
 * before multiplication and accumulation. This operator has no attributes.
 *
 * @par Inputs:
 * @li x: A 4D float16 or float32 tensor with logical format NCHW or NHWC.
 *        On Ascend 950PR/Ascend 950DT, all dimensions must be positive.
 *
 * @par Outputs:
 * @li sum: A float32 tensor with logical shape [N,C,1,1] for NCHW input or
 *          [N,1,1,C] for NHWC input. On Ascend 950PR/Ascend 950DT the storage format is ND.
 * @li square_sum: A float32 tensor with the same shape and storage format as sum.
 */

#ifndef OPS_PROTO_DEF_INTRAININGREDUCEV2
#define OPS_PROTO_DEF_INTRAININGREDUCEV2
REG_OP(INTrainingReduceV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(sum, TensorType({DT_FLOAT}))
    .OUTPUT(square_sum, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingReduceV2)
#endif // OPS_PROTO_DEF_INTRAININGREDUCEV2
} // namespace ge

#endif // OPS_NORM_IN_TRAINING_REDUCE_V2_PROTO_H_
