/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_GROUPED_QUANT_MAX_V2_H_
#define OP_API_INC_LEVEL2_ACLNN_GROUPED_QUANT_MAX_V2_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API /*
 * groupListOptional data contract (per the design specification):
 * groupListOptional[g] is the cumulative end row of group g on dim-0. Values
 * must be non-decreasing, within [0, x.shape[0]], and the last value must
 * equal x.shape[0]; adjacent equal values denote empty groups. These value
 * constraints are a CALLER-side input contract — the operator does not
 * validate them (consistent with V1 aclnnGroupedQuantMax); violating them
 * yields undefined results. The torch entry (cann_ops_nn.quant_max) enforces
 * the contract with a cached D2H validation.
 */
aclnnStatus aclnnGroupedQuantMaxV2GetWorkspaceSize(const aclTensor* x, const aclTensor* xScaleOptional,
                                                           const aclTensor* groupListOptional, const char* roundMode,
                                                           int64_t dstType, float dstTypeMax, const aclTensor* yOut,
                                                           const aclTensor* amaxOut, const aclTensor* yScaleOutOptional,
                                                           uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnGroupedQuantMaxV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_GROUPED_QUANT_MAX_V2_H_
