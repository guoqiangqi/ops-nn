/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_QUANT_MAX_V2_H_
#define OP_API_INC_LEVEL2_ACLNN_QUANT_MAX_V2_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API // groupListOptional[g] 表示第 g 组沿第 0 维的累计结束行号。边界必须单调不减、位于 [0,
          // x.shape[0]]，最后一个边界等于 x.shape[0]；相邻边界相等表示空组。与 V1 一致，ACLNN
          // 由调用方保证这些数值约束，违反约束的结果未定义；Torch 入口通过缓存的 D2H 检查约束。
    aclnnStatus
    aclnnQuantMaxV2GetWorkspaceSize(const aclTensor* x, const aclTensor* xScaleOptional,
                                    const aclTensor* groupListOptional, const char* roundMode, int64_t dstType,
                                    float dstTypeMax, const aclTensor* yOut, const aclTensor* amaxOut,
                                    const aclTensor* yScaleOutOptional, uint64_t* workspaceSize,
                                    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnQuantMaxV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_QUANT_MAX_V2_H_
