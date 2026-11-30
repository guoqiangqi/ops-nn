/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_ANTI_MX_QUANT_V2_H_
#define OP_API_INC_ACLNN_ANTI_MX_QUANT_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAntiMxQuantV2 第一段接口，显式指定反量化 blockSize。
 * blockSize: NVFP4 固定 16；FP4 + E8M0 固定 32；FP8 + E8M0 支持 32/64。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnAntiMxQuantV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* mxscale, int64_t axis, int64_t dstType, int64_t blockSize,
    const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnAntiMxQuantV2(void* workspace, uint64_t workspaceSize,
                                                                       aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_ANTI_MX_QUANT_V2_H_
