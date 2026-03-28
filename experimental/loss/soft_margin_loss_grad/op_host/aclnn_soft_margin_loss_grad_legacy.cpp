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

#include "aclnn_soft_margin_loss_grad_legacy.h"
#include "acl/acl_op_compiler.h"
#include <vector>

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
    uint64_t* workspaceSize)
{
    if (grad_output == nullptr || grad_output_buf == nullptr ||
        predict == nullptr || predict_buf == nullptr ||
        target == nullptr || target_buf == nullptr ||
        grad_input == nullptr || grad_input_buf == nullptr ||
        workspaceSize == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // 对于简单算子，workspace通常为0
    *workspaceSize = 0;
    return ACL_SUCCESS;
}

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
    aclrtStream stream)
{
    if (grad_output == nullptr || grad_output_buf == nullptr ||
        predict == nullptr || predict_buf == nullptr ||
        target == nullptr || target_buf == nullptr ||
        grad_input == nullptr || grad_input_buf == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const char* opType = "SoftMarginLossGrad";

    // 创建属性
    aclopAttr* attr = aclopCreateAttr();
    if (attr == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }

    aclopSetAttrInt(attr, "reduction", reduction);

    // 准备输入输出
    std::vector<const aclTensorDesc*> inputDescs = {grad_output, predict, target};
    std::vector<const aclDataBuffer*> inputBuffers = {grad_output_buf, predict_buf, target_buf};
    std::vector<const aclTensorDesc*> outputDescs = {grad_input};
    std::vector<aclDataBuffer*> outputBuffers = {grad_input_buf};

    // 执行算子
    aclError ret = aclopCompileAndExecute(
        opType,
        inputDescs.size(),
        inputDescs.data(),
        inputBuffers.data(),
        outputDescs.size(),
        outputDescs.data(),
        outputBuffers.data(),
        attr,
        ACL_ENGINE_SYS,
        ACL_COMPILE_SYS,
        nullptr,
        stream);

    aclopDestroyAttr(attr);
    return ret;
}
