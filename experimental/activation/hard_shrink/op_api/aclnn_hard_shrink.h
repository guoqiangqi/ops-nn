/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/**
 * @file aclnn_hard_shrink.h
 * @brief ACLNN L2 API 接口声明 - HardShrink 算子
 *
 * 两段式接口：
 * - aclnnHardShrinkGetWorkspaceSize: 计算 workspace 大小
 * - aclnnHardShrink: 执行计算
 */

#ifndef ACLNN_HARD_SHRINK_H_
#define ACLNN_HARD_SHRINK_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 计算执行 aclnnHardShrink 所需的 workspace 大小
 * @param self [in] 输入张量
 * @param lambd [in] 阈值参数（float 标量）
 * @param out [in] 输出张量
 * @param workspaceSize [out] 返回所需 workspace 大小
 * @param executor [out] 返回执行器
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnHardShrinkGetWorkspaceSize(
    const aclTensor *self,
    const aclScalar *lambd,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief 执行 HardShrink 算子计算
 * @param workspace [in] workspace 内存地址
 * @param workspaceSize [in] workspace 大小
 * @param executor [in] 执行器
 * @param stream [in] ACL 流
 * @return aclnnStatus 状态码
 */
ACLNN_API aclnnStatus aclnnHardShrink(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_HARD_SHRINK_H_
