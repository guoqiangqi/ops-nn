/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant.h
 * \brief l0op layer declaration of GroupedMatmulSituQuant.
 */
#ifndef OP_HOST_OP_API_GROUPED_MATMUL_SITU_QUANT_H
#define OP_HOST_OP_API_GROUPED_MATMUL_SITU_QUANT_H

#include <array>

#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"

namespace l0op {
constexpr size_t GROUPED_MATMUL_SITU_QUANT_OUT_NUM = 2; // output y and yScale

const std::array<aclTensor*, GROUPED_MATMUL_SITU_QUANT_OUT_NUM> GroupedMatmulSituQuant(
    const aclTensor* x, const aclTensor* weight, const aclTensor* deqScale, const aclTensor* perTokenScale,
    const aclTensor* groupList, double beta, double linearBeta, bool activateLeft, int64_t groupListType,
    aclOpExecutor* executor);
} // namespace l0op

#endif // OP_HOST_OP_API_GROUPED_MATMUL_SITU_QUANT_H
