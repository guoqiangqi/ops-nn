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
* @brief Computes per-channel raw sums and square sums for batch normalization training.

* @par Inputs:
* x: A tensor of type float16, float32 or bfloat16 containing training activations.
* Ascend 950PR/950DT supports NCHW rank 2-4, NHWC rank 4 and NCDHW rank 5.
* The channel axis is 1 for NCHW/NCDHW and 3 for NHWC (zero-based).

* @par Outputs:
* @li sum: A float32 tensor of logical shape [C]. Keeps the C axis and sums "x" over all other axes.
* Its graph descriptor has the same format as "x".
* @li square_sum: A float32 tensor of logical shape [C]. Keeps the C axis and sums the squares of "x"
* over all other axes. Its graph descriptor has the same format as "x".

* @attention Constraints:
* Squaring and accumulation use float32. This operator produces raw statistics for BNTrainingUpdate;
* it does not compute normalized outputs or update moving averages itself.
* The ACLNN entry aclnnBatchNormReduce has a separate contract: NCHW rank 4 input and two ND [C] outputs.
*/
#ifndef OPS_PROTO_DEF_BNTRAININGREDUCE
#define OPS_PROTO_DEF_BNTRAININGREDUCE
REG_OP(BNTrainingReduce)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(sum, TensorType({DT_FLOAT}))
    .OUTPUT(square_sum, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(BNTrainingReduce)
#endif // OPS_PROTO_DEF_BNTRAININGREDUCE
} // namespace ge

#endif // OPS_BN_TRAINING_REDUCE_PROTO_H_
