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
 * \file hadamard_dynamic_quant_v3.cpp
 * \brief HadamardDynamicQuantV3 Level 0 Operator implementation
 */

#include "hadamard_dynamic_quant_v3.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/format_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HadamardDynamicQuantV3);

const std::tuple<aclTensor*, aclTensor*> HadamardDynamicQuantV3(const aclTensor* x, const aclTensor* signH,
                                                               int64_t blockSize, int64_t dstType, bool isSignHNz,
                                                               aclTensor* yOut, aclTensor* scaleOut,
                                                               aclOpExecutor* executor)
{
    L0_DFX(HadamardDynamicQuantV3, x, signH, blockSize, dstType, isSignHNz, yOut, scaleOut);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(HadamardDynamicQuantV3, OP_INPUT(x, signH), OP_OUTPUT(yOut, scaleOut),
                                                 OP_ATTR(blockSize, dstType, isSignHNz));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return std::tuple(nullptr, nullptr),
                                         "HadamardDynamicQuantV3 add to aicore launch list failed.");
    return std::tie(yOut, scaleOut);
}

} // namespace l0op
