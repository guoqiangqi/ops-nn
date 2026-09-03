/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BN_TRAINING_REDUCE_PROTO_H_
#define OPS_BN_TRAINING_REDUCE_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Performs reduced batch normalization .

* @par Inputs:
* x: A tensor of type float16, float32 or bfloat16. It supports NCHW rank 2-4, NHWC rank 4 and NCDHW rank 5.
* It indicates the input tensor, that is, the original data to be normalized.

* @par Outputs:
* @li sum: A 1D tensor of type float32. It reduces all axes of "x" except C and contains one sum per channel.
* The shape of sum is consistent with the C axis of "x". Has the same format as "x".
* @li square_sum: A 1D tensor of type float32. It reduces all axes of "x" except C and contains one square sum per
* channel. The shape of square_sum is consistent with the C axis of "x". Has the same format as "x". \n

* @attention Constraints:
* This operator is a BatchNorm fusion operator for updating the moving
* averages for training.
* This operator is used in conjunction with BNTrainingReduce.
*/
REG_OP(BNTrainingReduce)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(sum, TensorType({DT_FLOAT}))
    .OUTPUT(square_sum, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(BNTrainingReduce)
} // namespace ge

#endif // OPS_BN_TRAINING_REDUCE_PROTO_H_
