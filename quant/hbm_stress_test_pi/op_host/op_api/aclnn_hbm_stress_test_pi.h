/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_HBM_STRESS_TEST_PI_H_
#define ACLNN_HBM_STRESS_TEST_PI_H_

#include "aclnn_util.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnHbmStressTestPiGetWorkspaceSize
 * inputGm : required
 * modeCount : required
 * jumpType : required
 * mteTime : required
 * nopTime : required
 * duration : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
ACLNN_API aclnnStatus aclnnHbmStressTestPiGetWorkspaceSize(const aclTensor* inputGm, int64_t modeCount,
                                                           int64_t jumpType, int64_t mteTime, int64_t nopTime,
                                                           int64_t duration, const aclTensor* out,
                                                           uint64_t* workspaceSize, aclOpExecutor** executor,
                                                           int64_t shapeout);

/* funtion: aclnnHbmStressTestPi
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
ACLNN_API aclnnStatus aclnnHbmStressTestPi(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
