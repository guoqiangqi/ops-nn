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
 * @file aclnn_fake_quant_with_min_max_vars.h
 * @brief ACLNN L2 API for FakeQuantWithMinMaxVars operator
 *
 * Two-phase API:
 * - GetWorkspaceSize: compute workspace size and create executor
 * - aclnnFakeQuantWithMinMaxVars: execute computation
 */

#ifndef ACLNN_FAKE_QUANT_WITH_MIN_MAX_VARS_H_
#define ACLNN_FAKE_QUANT_WITH_MIN_MAX_VARS_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute workspace size for FakeQuantWithMinMaxVars
 * @param x [in] Input float32 tensor (any rank 1~8)
 * @param min [in] Min value scalar tensor (float32, shape=[1])
 * @param max [in] Max value scalar tensor (float32, shape=[1])
 * @param num_bits [in] Quantization bit width, range [2, 16]
 * @param narrow_range [in] Use narrow quantization range
 * @param y [in] Output float32 tensor (same shape as x)
 * @param workspaceSize [out] Required workspace size in bytes
 * @param executor [out] Operator executor
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxVarsGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *min,
    const aclTensor *max,
    int64_t num_bits,
    bool narrow_range,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute FakeQuantWithMinMaxVars operator
 * @param workspace [in] Workspace memory on device
 * @param workspaceSize [in] Workspace size in bytes
 * @param executor [in] Operator executor
 * @param stream [in] ACL stream
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxVars(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_FAKE_QUANT_WITH_MIN_MAX_VARS_H_