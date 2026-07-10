/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_relu6_d.h
 * @brief ACLNN L2 API 接口声明 - Relu6D（aclnn_inner，内部 UT/ST 精度验收）
 *
 * ACLNN 两段式接口（DESIGN.md §2.1）：
 * - aclnnRelu6DGetWorkspaceSize: 计算 workspace 大小（本算子预期 0），创建执行器
 * - aclnnRelu6D:                 执行计算
 *
 * 算子语义：y = min(max(x, 0), 6*scale)；out dtype/shape 与 x 一致，out 不支持空指针。
 */

#ifndef ACLNN_RELU6_D_H_
#define ACLNN_RELU6_D_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 计算执行 aclnnRelu6D 所需的 workspace 大小
 * @param x [in] 输入张量；逐元素 clamp 到 [0, 6*scale]
 * @param scale [in] 阈值缩放系数；上界阈值 = 6*scale，默认语义值 1.0
 * @param out [in] 输出张量；dtype/shape 与 x 一致
 * @param workspaceSize [out] 返回所需 workspace 大小（本算子预期 0）
 * @param executor [out] 返回执行器
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnRelu6DGetWorkspaceSize(const aclTensor* x, double scale, aclTensor* out,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief 执行 Relu6D 算子计算
 * @param workspace [in] workspace 内存地址
 * @param workspaceSize [in] workspace 大小
 * @param executor [in] 执行器
 * @param stream [in] ACL 流
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnRelu6D(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_RELU6_D_H_
