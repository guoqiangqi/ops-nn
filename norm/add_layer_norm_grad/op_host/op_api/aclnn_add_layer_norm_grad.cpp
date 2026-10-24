/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_add_layer_norm_grad.h"
#include "aclnn_kernels/common/op_error_check.h"

#ifdef __cplusplus
extern "C" {
#endif

extern aclnnStatus aclnnInnerAddLayerNormGradGetWorkspaceSize(const aclTensor* dy, const aclTensor* x1,
                                                              const aclTensor* x2, const aclTensor* rstd,
                                                              const aclTensor* mean, const aclTensor* gamma,
                                                              const aclTensor* dsumOptional, const aclTensor* dxOut,
                                                              const aclTensor* dgammaOut, const aclTensor* dbetaOut,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor);

extern aclnnStatus aclnnInnerAddLayerNormGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream);

aclnnStatus aclnnAddLayerNormGradGetWorkspaceSize(const aclTensor* dy, const aclTensor* x1, const aclTensor* x2,
                                                  const aclTensor* rstd, const aclTensor* mean, const aclTensor* gamma,
                                                  const aclTensor* dsumOptional, const aclTensor* dxOut,
                                                  const aclTensor* dgammaOut, const aclTensor* dbetaOut,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    OP_CHECK_NULL(dy, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(rstd, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(mean, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gamma, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dxOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dgammaOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dbetaOut, return ACLNN_ERR_PARAM_NULLPTR);

    if (dsumOptional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(dsumOptional, dy, return ACLNN_ERR_PARAM_INVALID);
    }

    // 连续化、数据类型检查、平台分派及三个输出继续由自动生成的入口处理。
    return aclnnInnerAddLayerNormGradGetWorkspaceSize(dy, x1, x2, rstd, mean, gamma, dsumOptional, dxOut, dgammaOut,
                                                      dbetaOut, workspaceSize, executor);
}

aclnnStatus aclnnAddLayerNormGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAddLayerNormGrad(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
