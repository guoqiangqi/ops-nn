/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_ADD_LAYER_NORM_GRAD_H_
#define OP_API_INC_ACLNN_ADD_LAYER_NORM_GRAD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAddLayerNormGrad的第一段接口。dsumOptional存在时，shape必须与dy完全一致。
 * @domain aclnn_ops_train
 */
ACLNN_API aclnnStatus aclnnAddLayerNormGradGetWorkspaceSize(const aclTensor* dy, const aclTensor* x1,
                                                            const aclTensor* x2, const aclTensor* rstd,
                                                            const aclTensor* mean, const aclTensor* gamma,
                                                            const aclTensor* dsumOptional, const aclTensor* dxOut,
                                                            const aclTensor* dgammaOut, const aclTensor* dbetaOut,
                                                            uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnAddLayerNormGrad的第二段接口，执行第一段构建的计算流程。
 */
ACLNN_API aclnnStatus aclnnAddLayerNormGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_ADD_LAYER_NORM_GRAD_H_
