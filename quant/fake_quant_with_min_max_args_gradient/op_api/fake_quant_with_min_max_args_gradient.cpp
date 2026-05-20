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
 * \file fake_quant_with_min_max_args_gradient.cpp
 * \brief
 */

#include "fake_quant_with_min_max_args_gradient.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FakeQuantWithMinMaxArgsGradient);

const aclTensor* FakeQuantWithMinMaxArgsGradient(
    const aclTensor* gradients, const aclTensor* x, float min, float max, int64_t numBits, bool narrowRange,
    aclOpExecutor* executor)
{
    L0_DFX(FakeQuantWithMinMaxArgsGradient, gradients, x, min, max, numBits, narrowRange);

    auto out = executor->AllocTensor(x->GetStorageShape(), x->GetDataType(), x->GetStorageFormat());

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FakeQuantWithMinMaxArgsGradient, OP_INPUT(gradients, x), OP_OUTPUT(out),
        OP_ATTR(min, max, numBits, narrowRange));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FakeQuantWithMinMaxArgsGradientAiCore ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return out;
}
} // namespace l0op
