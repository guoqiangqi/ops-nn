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
 * @file aclnn_apply_adagrad_v2d.h
 * @brief ACLNN L2 API 接口声明 - ApplyAdagradV2D
 *
 * ACLNN 两段式接口：
 * - aclnnApplyAdagradV2DGetWorkspaceSize: 计算 workspace 大小，创建执行器
 * - aclnnApplyAdagradV2D: 执行计算
 */

#ifndef ACLNN_APPLY_ADAGRAD_V2D_H_
#define ACLNN_APPLY_ADAGRAD_V2D_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 计算执行 aclnnApplyAdagradV2D 所需的 workspace 大小
 * @param var [in] 模型参数（权重）
 * @param accum [in] 梯度平方累积和
 * @param lr [in] 学习率标量
 * @param grad [in] 当前梯度
 * @param epsilon [in] 数值稳定性参数
 * @param updateSlots [in] 是否更新 accum
 * @param outVar [in] 输出：更新后的模型参数
 * @param outAccum [in] 输出：更新后的梯度平方累积和
 * @param workspaceSize [out] 返回所需 workspace 大小
 * @param executor [out] 返回执行器
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnApplyAdagradV2DGetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *accum,
    const aclTensor *grad,
    double lr,
    double epsilon,
    bool updateSlots,
    aclTensor *outVar,
    aclTensor *outAccum,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief 执行 ApplyAdagradV2D 算子计算
 * @param workspace [in] workspace 内存地址
 * @param workspaceSize [in] workspace 大小
 * @param executor [in] 执行器
 * @param stream [in] ACL 流
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnApplyAdagradV2D(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_ADAGRAD_V2D_H_
