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

namespace {
constexpr size_t MIN_DIM_NUM = 1;
constexpr size_t MAX_DIM_NUM = 8;

bool CheckNormalizedShapes(const aclTensor* dy, const aclTensor* mean, const aclTensor* gamma)
{
    OP_CHECK_MIN_DIM(dy, MIN_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(dy, MAX_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(gamma, MIN_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_DIM_NUM, return false);

    const auto& dyShape = dy->GetViewShape();
    const auto& gammaShape = gamma->GetViewShape();
    const size_t dyRank = dyShape.GetDimNum();
    const size_t gammaRank = gammaShape.GetDimNum();
    if (gammaRank > dyRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma rank %zu must not exceed the dy rank %zu.", gammaRank, dyRank);
        return false;
    }
    OP_CHECK_WRONG_DIMENSION(mean, dyRank, return false);

    const size_t normStart = dyRank - gammaRank;
    for (size_t i = 0; i < gammaRank; ++i) {
        if (gammaShape.GetDim(i) != dyShape.GetDim(normStart + i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma shape must match the normalized trailing dimensions of dy.");
            return false;
        }
    }

    const auto& meanShape = mean->GetViewShape();
    for (size_t i = 0; i < dyRank; ++i) {
        const int64_t expectedDim = i < normStart ? dyShape.GetDim(i) : 1;
        if (meanShape.GetDim(i) != expectedDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The mean and rstd shapes must match dy before the normalized axes and be 1 on those axes.");
            return false;
        }
    }
    return true;
}
} // namespace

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

    OP_CHECK_SHAPE_NOT_EQUAL(x1, dy, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(x2, dy, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(dxOut, dy, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(mean, rstd, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(dgammaOut, gamma, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(dbetaOut, gamma, return ACLNN_ERR_PARAM_INVALID);
    if (dsumOptional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(dsumOptional, dy, return ACLNN_ERR_PARAM_INVALID);
    }
    if (!CheckNormalizedShapes(dy, mean, gamma)) {
        return ACLNN_ERR_PARAM_INVALID;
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
