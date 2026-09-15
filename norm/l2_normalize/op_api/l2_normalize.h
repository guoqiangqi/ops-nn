/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file l2_normalize.h
 * @brief ACLNN L0 API 接口声明 - L2Normalize
 *
 * L0 API 是 ACLNN 底层实现，由 L2 API（aclnn_l2_normalize.cpp）调用。
 * 职责：Kernel 调度（ADD_TO_LAUNCHER_LIST_AICORE 走本包 vendor 注册的
 * L2Normalize tiling + kernel binary）。
 */

#ifndef OP_API_INC_LEVEL0_L2_NORMALIZE_H_
#define OP_API_INC_LEVEL0_L2_NORMALIZE_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* L2Normalize(const aclTensor* x, const aclIntArray* axis, float eps, aclTensor* out,
                             aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_L2_NORMALIZE_H_
