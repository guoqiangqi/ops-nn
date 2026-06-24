/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef FUSED_LINEAR_SILU_L0_API_H_
#define FUSED_LINEAR_SILU_L0_API_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor *FusedLinearSilu(
    const aclTensor *x, const aclTensor *weight, const aclTensor *bias, aclOpExecutor *executor);

} // namespace l0op

#endif // FUSED_LINEAR_SILU_L0_API_H_
