/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_proto.h
 * \brief
 */
#ifndef OPS_SYNC_BATCH_NORM_GSC_PROTO_H_
#define OPS_SYNC_BATCH_NORM_GSC_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief After the mean and reciprocal of standard deviation(invert_std) are separately calculated on each device,
* the mena and reciprocal of standard deviation(invert_std) data on each device are normlized,
* a total mean and reciprocal of standard deviation(invert_std) are returned, and running_var are updated.

* @par Inputs:
* include:
* @li mean_all: A Tensor. The mean of each device. Must be one of the following types: float16, float32, bfloat16.
* @li invert_std_all: A Tensor. Reciprocal of the variances of each device. Must be one of the following types: float16, float32, bfloat16.
* @li count_all: A Tensor. Number of data for each device. Must be one of the following types: float16, float32, bfloat16.
* @li mean_broadcast: A Tensor. The overall average and broadcast. Must be one of the following types: float16, float32, bfloat16.
* @li count_sum: A Tensor. General statistics. Must be one of the following types: float16, float32, bfloat16.
* @li running_var: A Tensor. Runtime variance. Must be one of the following types: float16, float32, bfloat16. \n

* @par Attributes:
* Two Attributes, including:
* @li momentum: An optional float. Defaults to 0.01. \n
* @li epsilon: An optional float. Defaults to 0.00001. \n

* @par Outputs:
* include:
* @li invert_std: A Tensor. It's inverse of total variance. Must be one of the following types: float16, float32, bfloat16.
* @li running_var_update: A Tensor. It's moving variance of each device after the update. Must be one of the following types: float16, float32, bfloat16. \n

* @par Third-party framework compatibility
* ReduceMeanWithCount and SyncBatchNormGatherStatsWithCounts and SyncBNTrainingUpdate
* compatible with the Pytorch operator BatchNormGatherStatsWithCounts.
*/
REG_OP(SyncBatchNormGatherStatsWithCounts)
    .INPUT(mean_all, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(invert_std_all, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(count_all, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(mean_broadcast, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(count_sum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(running_var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(invert_std, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(running_var_update, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(momentum, Float, 0.01f)
    .ATTR(epsilon, Float, 0.00001f)
    .OP_END_FACTORY_REG(SyncBatchNormGatherStatsWithCounts)

} // namespace ge

#endif // OPS_SYNC_BATCH_NORM_GSC_PROTO_H_
