/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file fake_quant_with_min_max_vars.cpp
 * @brief ACLNN L0 API implementation for FakeQuantWithMinMaxVars
 *
 * L0 API: shape inference, kernel dispatch
 */

#include "fake_quant_with_min_max_vars.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FakeQuantWithMinMaxVars);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT
};

static bool IsAiCoreSupport(const aclTensor* x, int64_t num_bits)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "FakeQuantWithMinMaxVars only supported on DAV_3510 (Ascend950). npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "FakeQuantWithMinMaxVars only supports float32. dtype=%d.",
                     static_cast<int>(x->GetDataType())),
             return false);
    OP_CHECK(num_bits >= 2 && num_bits <= 16,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "num_bits must be in [2,16], got %ld.", num_bits),
             return false);
    return true;
}

static bool FakeQuantWithMinMaxVarsInferShape(
    const op::Shape& xShape, op::Shape& outShape)
{
    // y.shape = x.shape (per-tensor elementwise)
    outShape = xShape;
    return true;
}

static const aclTensor* FakeQuantWithMinMaxVarsAiCore(
    const aclTensor* x, const aclTensor* min, const aclTensor* max,
    int64_t num_bits, bool narrow_range,
    const aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(FakeQuantWithMinMaxVarsAiCore, x, min, max, y);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(FakeQuantWithMinMaxVars,
        OP_INPUT(x, min, max),
        OP_ATTR(num_bits, narrow_range),
        OP_OUTPUT(y));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FakeQuantWithMinMaxVarsAiCore failed."),
        return nullptr);
    return y;
}

const aclTensor* FakeQuantWithMinMaxVars(
    const aclTensor* x, const aclTensor* min, const aclTensor* max,
    int64_t num_bits, bool narrow_range,
    const aclTensor* y, aclOpExecutor* executor)
{
    Shape outShape;
    const aclTensor* out = nullptr;

    OP_CHECK(FakeQuantWithMinMaxVarsInferShape(x->GetViewShape(), outShape),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Infer shape failed."), return nullptr);

    out = executor->AllocTensor(outShape, x->GetDataType());

    OP_CHECK(IsAiCoreSupport(x, num_bits),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return nullptr);

    return FakeQuantWithMinMaxVarsAiCore(x, min, max, num_bits, narrow_range, out, executor);
}

}  // namespace l0op