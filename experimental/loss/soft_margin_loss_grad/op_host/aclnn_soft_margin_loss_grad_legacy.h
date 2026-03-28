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
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#ifndef ACLNN_SOFT_MARGIN_LOSS_GRAD_LEGACY_H
#define ACLNN_SOFT_MARGIN_LOSS_GRAD_LEGACY_H

#include "acl/acl.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 计算SoftMarginLossGrad算子的workspace大小 (CANN 8.5.0 Legacy API)
 * @param grad_output 梯度输出张量描述符
 * @param predict 预测值张量描述符
 * @param target 目标值张量描述符
 * @param reduction 归约模式 (0: none, 1: mean, 2: sum)
 * @param grad_input 梯度输入张量描述符
 * @param workspaceSize 返回的workspace大小
 * @return ACL_SUCCESS 成功，其他值失败
 */
aclError aclnnSoftMarginLossGradGetWorkspaceSizeLegacy(
    const aclTensorDesc* grad_output,
    const aclDataBuffer* grad_output_buf,
    const aclTensorDesc* predict,
    const aclDataBuffer* predict_buf,
    const aclTensorDesc* target,
    const aclDataBuffer* target_buf,
    int64_t reduction,
    const aclTensorDesc* grad_input,
    aclDataBuffer* grad_input_buf,
    uint64_t* workspaceSize);

/**
 * @brief 执行SoftMarginLossGrad算子 (CANN 8.5.0 Legacy API)
 * @param workspace workspace内存地址
 * @param workspaceSize workspace大小
 * @param grad_output 梯度输出张量描述符
 * @param predict 预测值张量描述符
 * @param target 目标值张量描述符
 * @param reduction 归约模式
 * @param grad_input 梯度输入张量描述符
 * @param stream ACL stream
 * @return ACL_SUCCESS 成功，其他值失败
 */
aclError aclnnSoftMarginLossGradLegacy(
    void* workspace,
    uint64_t workspaceSize,
    const aclTensorDesc* grad_output,
    const aclDataBuffer* grad_output_buf,
    const aclTensorDesc* predict,
    const aclDataBuffer* predict_buf,
    const aclTensorDesc* target,
    const aclDataBuffer* target_buf,
    int64_t reduction,
    const aclTensorDesc* grad_input,
    aclDataBuffer* grad_input_buf,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SOFT_MARGIN_LOSS_GRAD_LEGACY_H
