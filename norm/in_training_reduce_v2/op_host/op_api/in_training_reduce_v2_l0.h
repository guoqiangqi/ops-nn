/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_LEVEL0_IN_TRAINING_REDUCE_V2_L0_H_
#define OP_API_INC_LEVEL0_IN_TRAINING_REDUCE_V2_L0_H_

#include <array>
#include "opdev/op_executor.h"

namespace l0op {
// InTrainingReduceV2 的 L0 launcher：把连续化后的 x 送入已注册的 AICORE kernel `InTrainingReduceV2`，
// 产出 sum / squareSum（均 fp32、format 跟随 x、shape=outShape=[N,C,1,1] 或 5D [N,C,1,1,1]）。
// 返回 {sum, squareSum}；失败返回 {nullptr, nullptr}。
const std::array<aclTensor*, 2> InTrainingReduceV2(const aclTensor* x, const op::Shape& outShape,
                                                   aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_IN_TRAINING_REDUCE_V2_L0_H_
