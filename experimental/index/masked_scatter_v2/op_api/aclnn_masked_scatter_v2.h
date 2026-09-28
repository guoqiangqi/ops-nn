/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_masked_scatter_v2.h
 * \brief public aclnn two-stage API of MaskedScatterV2
 */
#ifndef __ACLNN_MASKED_SCATTER_V2_H__
#define __ACLNN_MASKED_SCATTER_V2_H__
#include "aclnn/acl_nn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 说明（详细见 docs/aclnnMaskedScatterV2.md）：
 * self 为输入 x，mask 为布尔掩码，updates 为待散列数据，out 为结果输出。
 */
aclnnStatus aclnnMaskedScatterV2GetWorkspaceSize(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                                 aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnMaskedScatterV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif // __ACLNN_MASKED_SCATTER_V2_H__
