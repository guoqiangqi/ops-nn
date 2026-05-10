/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_FOREACH_EXPM1_H_
#define OP_API_INC_LEVEL2_ACLNN_FOREACH_EXPM1_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnForeachExpm1的第一段接口，计算workspace大小
 * @domain aclnn_ops_train
 * @param [in] x: Device侧的aclTensorList，表示输入张量列表。
 * 支持非连续的Tensor，数据格式支持ND，支持类型：BFLOAT16, FLOAT16, FLOAT32, INT16, INT8, UINT8
 * @param [out] out: Device侧的aclTensorList，表示输出张量列表，与x的shape和dtype一致。
 * @param [out] workspaceSize: 返回需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnForeachExpm1GetWorkspaceSize(
    const aclTensorList* x,
    const aclTensorList* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnForeachExpm1的第二段接口，执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存地址。
 * @param [in] workspaceSize: workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnForeachExpm1(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif