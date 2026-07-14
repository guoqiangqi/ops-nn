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
 * @file aclnn_smooth_l1_loss_grad.h
 * @brief ACLNN L2 API 接口声明 - SmoothL1LossGrad
 *
 * ACLNN 两段式接口（DESIGN.md §2.1）：
 * - aclnnSmoothL1LossGradGetWorkspaceSize: 计算 workspace 大小（本算子预期 0），创建执行器
 * - aclnnSmoothL1LossGrad:                 执行计算
 *
 * 算子语义：gradient = clamp((predict-label)/sigma, -1, 1) * dout；
 * gradient dtype/shape 与 predict 一致，gradient 不支持空指针。
 */

#ifndef ACLNN_SMOOTH_L1_LOSS_GRAD_H_
#define ACLNN_SMOOTH_L1_LOSS_GRAD_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 计算执行 aclnnSmoothL1LossGrad 所需的 workspace 大小
 * @param predict [in] 预测值张量
 * @param label [in] 目标值张量；shape/dtype 与 predict 一致
 * @param dout [in] 上游梯度张量；shape/dtype 与 predict 一致
 * @param sigma [in] 平滑阈值；取值 > 0，默认 1.0
 * @param gradient [in] 输出梯度张量；dtype/shape 与 predict 一致
 * @param workspaceSize [out] 返回所需 workspace 大小（本算子预期 0）
 * @param executor [out] 返回执行器
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnSmoothL1LossGradGetWorkspaceSize(
    const aclTensor *predict,
    const aclTensor *label,
    const aclTensor *dout,
    double sigma,
    aclTensor *gradient,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief 执行 SmoothL1LossGrad 算子计算
 * @param workspace [in] workspace 内存地址
 * @param workspaceSize [in] workspace 大小
 * @param executor [in] 执行器
 * @param stream [in] ACL 流
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnSmoothL1LossGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SMOOTH_L1_LOSS_GRAD_H_
