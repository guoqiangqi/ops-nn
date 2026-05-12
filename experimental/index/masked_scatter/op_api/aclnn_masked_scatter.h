/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_EXPERIMENTAL_MASKED_SCATTER_H_
#define OP_API_INC_EXPERIMENTAL_MASKED_SCATTER_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMaskedScatter的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：根据掩码mask张量中元素为True的位置，复制updates中的元素到输出张量y的对应位置上。
 * 实验版算子，支持BF16数据类型。
 *
 * @param [in] x: npu device侧的aclTensor，数据类型支持FLOAT、FLOAT16、BF16、INT8、INT16、INT32、INT64、UINT8。
 * 支持非连续的Tensor，数据格式支持ND。
 * @param [in] mask: npu device侧的aclTensor，数据类型支持BOOL、UINT8。shape需要与x保持一致。
 * @param [in] updates: npu device侧的aclTensor，数据类型需要与x相同。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMaskedScatterGetWorkspaceSize(
    const aclTensor* x, const aclTensor* mask, const aclTensor* updates,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMaskedScatter的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus
aclnnMaskedScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

/**
 * @brief aclnnInplaceMaskedScatter的第一段接口，Inplace版本：计算workspace大小。
 * @param [in] self: npu device侧的aclTensor，作为输入且作为输出（Inplace修改）。
 * @param [in] mask: npu device侧的aclTensor，数据类型支持BOOL、UINT8。shape需要与self保持一致。
 * @param [in] source: npu device侧的aclTensor，数据类型需要与self相同。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnInplaceMaskedScatterGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mask, const aclTensor* source,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnInplaceMaskedScatter的第二段接口，用于执行计算（Inplace版本）。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus
aclnnInplaceMaskedScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_EXPERIMENTAL_MASKED_SCATTER_H_
