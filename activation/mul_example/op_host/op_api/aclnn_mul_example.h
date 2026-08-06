/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#ifndef ACLNN_MUL_EXAMPLE_H_
#define ACLNN_MUL_EXAMPLE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMulExample 第一段接口：计算 workspace 大小并生成执行器。
 * @param [in] x1 输入张量 x1，npu device 侧 aclTensor；dtype 支持
 * FLOAT、INT32； 支持非连续，格式 ND，维度不超过 8。
 * @param [in] x2 输入张量 x2，npu device 侧 aclTensor；dtype 需与 x1 一致；
 * 支持非连续，格式 ND，维度不超过 8。
 * @param [in] out 输出张量，npu device 侧 aclTensor；dtype 需与 x1 一致，shape
 * 与 x1 一致； 支持非连续，格式 ND，维度不超过 8。
 * @param [out] workspaceSize 需在 device 侧申请的 workspace 字节数。
 * @param [out] executor 执行器。
 * @return aclnnStatus。
 */
ACLNN_API aclnnStatus aclnnMulExampleGetWorkspaceSize(const aclTensor *x1,
                                                      const aclTensor *x2,
                                                      const aclTensor *out,
                                                      uint64_t *workspaceSize,
                                                      aclOpExecutor **executor);

/**
 * @brief aclnnMulExample 第二段接口：在指定 stream 上执行计算。
 * @param [in] workspace device 侧 workspace 指针。
 * @param [in] workspaceSize workspace 大小，由 aclnnMulExampleGetWorkspaceSize
 * 返回。
 * @param [in] executor 执行器。
 * @param [in] stream aclrtStream。
 * @return aclnnStatus。
 */
ACLNN_API aclnnStatus aclnnMulExample(void *workspace, uint64_t workspaceSize,
                                      aclOpExecutor *executor,
                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_MUL_EXAMPLE_H_
