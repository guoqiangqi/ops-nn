/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_apply_adagrad_da.h
 * @brief ACLNN L2 API 接口声明 - ApplyAdagradDA（Inplace 两段式）
 *
 * 4 tensor (var, ga, gsa, grad) +
 * 4 attr   (lr: double, l1: double, l2: double, global_step: int64_t) +
 * 3 tensor 输出 (varOutOut, gaOutOut, gsaOutOut) +
 * (workspaceSize, executor)
 *
 * 语义：对 var/ga/gsa 进行 inplace 更新（selfRef 模式）。
 */

#ifndef ACLNN_APPLY_ADAGRAD_DA_H_
#define ACLNN_APPLY_ADAGRAD_DA_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnApplyAdagradDAGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* gradientAccumulator,
    const aclTensor* gradientSquaredAccumulator,
    const aclTensor* grad,
    double           lr,
    double           l1,
    double           l2,
    int64_t          globalStep,
    const aclTensor* varOutOut,
    const aclTensor* gradientAccumulatorOutOut,
    const aclTensor* gradientSquaredAccumulatorOutOut,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

ACLNN_API aclnnStatus aclnnApplyAdagradDA(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_APPLY_ADAGRAD_DA_H_
