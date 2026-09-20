/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LP_NORM_REDUCE_H_
#define OP_API_INC_LP_NORM_REDUCE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Calculates the workspace size and prepares the LpNormReduce executor.
 * @domain aclnn_ops_infer
 */
ACLNN_API aclnnStatus aclnnLpNormReduceGetWorkspaceSize(const aclTensor* x, int64_t p,
                                                        const aclIntArray* axesOptional, bool keepdim, double epsilon,
                                                        const aclTensor* out, uint64_t* workspaceSize,
                                                        aclOpExecutor** executor);

/**
 * @brief Executes LpNormReduce.
 */
ACLNN_API aclnnStatus aclnnLpNormReduce(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LP_NORM_REDUCE_H_
