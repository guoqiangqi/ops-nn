/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_H_
#define OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSwigluGroupQuant的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 * @param [in] x: 输入张量
 * @param [in] weight: 可选权重张量
 * @param [in] groupIndex: 可选分组索引张量
 * @param [in] scale: 可选缩放张量
 * @param [out] y: 输出张量
 * @param [out] yScale: 输出缩放张量
 * @param [out] yOrigin: 输出原始张量
 * @param [out] workspaceSize: 返回workspace大小
 * @param [out] executor: 返回op执行器
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnSwigluGroupQuantGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, const aclTensor* scale,
    aclTensor* y, aclTensor* yScale, aclTensor* yOrigin,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnSwigluGroupQuant的第二段接口，用于执行计算。
 * @param [in] workspace: workspace内存起址
 * @param [in] workspaceSize: workspace大小
 * @param [in] executor: op执行器
 * @param [in] stream: acl stream流
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnSwigluGroupQuant(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_H_
