/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file bn3d_training_update.h
 * \brief
 */
#ifndef OP_API_INC_LEVEL0_BN3D_TRAINING_UPDATE_H_
#define OP_API_INC_LEVEL0_BN3D_TRAINING_UPDATE_H_

#include "opdev/op_executor.h"

namespace l0op {
constexpr size_t BN3D_TRAINING_UPDATE_OUT_NUM = 5;

const std::array<aclTensor*, BN3D_TRAINING_UPDATE_OUT_NUM> Bn3dTrainingUpdate(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* scale,
    const aclTensor* offset, const aclTensor* mean, const aclTensor* variance, double factor, double epsilon,
    aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_BN3D_TRAINING_UPDATE_H_
