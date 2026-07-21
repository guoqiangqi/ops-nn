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
 * \file fused_adamw_aclnn_api.h
 * \brief
 */
#ifndef ACLNN_FUSED_ADAMW_H_
#define ACLNN_FUSED_ADAMW_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFusedAdamWGetWorkspaceSize(const aclTensorList* params, const aclTensorList* grads,
                                            const aclTensorList* expAvgs, const aclTensorList* expAvgSqs,
                                            const aclTensorList* maxExpAvgSqs, const aclTensorList* stateSteps,
                                            const aclTensor* gradScale, double lr, double beta1, double beta2,
                                            double weightDecay, double eps, bool amsgrad, bool maximize,
                                            const aclTensorList* paramsRef, const aclTensorList* gradsRef,
                                            const aclTensorList* expAvgsRef, const aclTensorList* expAvgSqsRef,
                                            const aclTensorList* maxExpAvgSqsRef, uint64_t* workspaceSize,
                                            aclOpExecutor** executor);

aclnnStatus aclnnFusedAdamW(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_FUSED_ADAMW_H_