/**
 * Copyright (c) 2026 qi-wutu.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_dynamic_block_quant.h"
#include "aclnn_dynamic_block_quant_v2.h"
#include "aclnnInner_dynamic_block_quant.h"
#include "aclnnInner_dynamic_block_quant_v2.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

namespace {
aclnnStatus CheckOutputLayout(const aclTensor* x, const aclTensor* yOut, const aclTensor* scaleOut)
{
    // Let the generated interface report missing required tensors.
    if (x == nullptr || yOut == nullptr || scaleOut == nullptr) {
        return ACLNN_SUCCESS;
    }
    if (!op::IsContiguous(yOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!op::IsContiguous(scaleOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnDynamicBlockQuantGetWorkspaceSize(const aclTensor* x, double minScale, char* roundModeOptional,
                                                   int64_t dstType, int64_t rowBlockSize, int64_t colBlockSize,
                                                   const aclTensor* yOut, const aclTensor* scaleOut,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    const auto status = CheckOutputLayout(x, yOut, scaleOut);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    return aclnnInnerDynamicBlockQuantGetWorkspaceSize(x, minScale, roundModeOptional, dstType, rowBlockSize,
                                                       colBlockSize, yOut, scaleOut, workspaceSize, executor);
}

aclnnStatus aclnnDynamicBlockQuantV2GetWorkspaceSize(const aclTensor* x, double minScale, char* roundModeOptional,
                                                     int64_t dstType, int64_t rowBlockSize, int64_t colBlockSize,
                                                     double dstTypeMax, const aclTensor* yOut,
                                                     const aclTensor* scaleOut, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    const auto status = CheckOutputLayout(x, yOut, scaleOut);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    return aclnnInnerDynamicBlockQuantV2GetWorkspaceSize(x, minScale, roundModeOptional, dstType, rowBlockSize,
                                                         colBlockSize, dstTypeMax, yOut, scaleOut, workspaceSize,
                                                         executor);
}

aclnnStatus aclnnDynamicBlockQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerDynamicBlockQuant(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnDynamicBlockQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    return aclnnInnerDynamicBlockQuantV2(workspace, workspaceSize, executor, stream);
}
