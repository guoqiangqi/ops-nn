/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/**
 * @file hard_shrink.h
 * @brief ACLNN L0 API 接口声明 - HardShrink 算子
 */

#ifndef OP_API_INC_LEVEL0_HARD_SHRINK_H_
#define OP_API_INC_LEVEL0_HARD_SHRINK_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* HardShrink(const aclTensor* self, const aclScalar* lambd, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_HARD_SHRINK_H_
