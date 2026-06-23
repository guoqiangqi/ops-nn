/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */

#ifndef OP_API_INC_LEVEL0_MAX_POOL_V3_H_
#define OP_API_INC_LEVEL0_MAX_POOL_V3_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor *MaxPoolV3(const aclTensor *x, const aclIntArray *ksize,
                            const aclIntArray *strides, const aclIntArray *pads,
                            bool ceilMode, aclTensor *out, aclOpExecutor *executor);

}  // namespace l0op

#endif
