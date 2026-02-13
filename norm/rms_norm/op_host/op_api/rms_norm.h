/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_RMS_NORM_H_
#define OP_API_INC_LEVEL0_RMS_NORM_H_

#include "opdev/op_executor.h"

namespace l0op {
constexpr size_t RMS_NORM_OUT_NUM = 2;

struct RmsNormParams {
    const aclTensor* input;
    const aclTensor* gamma;
    const aclTensor* rstd;
    double eps;
};

const std::array<aclTensor*, RMS_NORM_OUT_NUM> RmsNorm(
    const RmsNormParams& params, aclOpExecutor* executor);
}
#endif // OP_API_INC_LEVEL0_RMS_NORM_H_
