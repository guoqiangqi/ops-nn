/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * calution: this file was generated automatically do not change it.
 */

#ifndef ACLNN_IN_TRAINING_UPDATE_V2_H_
#define ACLNN_IN_TRAINING_UPDATE_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnInTrainingUpdateV2GetWorkspaceSize
 * parameters :
 * x : required
 * sum : required
 * squareSum : required
 * gammaOptional : optional
 * betaOptional : optional
 * meanOptional : optional
 * varianceOptional : optional
 * momentum : optional
 * epsilon : optional
 * yOut : required
 * batchMeanOut : required
 * batchVarianceOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default"))) aclnnStatus aclnnInTrainingUpdateV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* gammaOptional,
    const aclTensor* betaOptional, const aclTensor* meanOptional, const aclTensor* varianceOptional, double momentum,
    double epsilon, const aclTensor* yOut, const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/* function: aclnnInTrainingUpdateV2
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default"))) aclnnStatus aclnnInTrainingUpdateV2(void* workspace, uint64_t workspaceSize,
                                                                           aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
