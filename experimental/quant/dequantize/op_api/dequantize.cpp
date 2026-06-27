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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "dequantize.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Dequantize);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_INT8, DataType::DT_UINT8, DataType::DT_INT32
};

static bool IsAiCoreSupport(const aclTensor* x)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dequantize not supported on this platform: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dequantize not supported: dtype x=%d.",
                     static_cast<int>(x->GetDataType())),
             return false);
    return true;
}

static bool DequantizeInferShape(const op::Shape& xShape, const op::Shape& rangeShape,
                                   op::Shape& outShape)
{
    OP_CHECK(BroadcastInferShape(xShape, rangeShape, outShape),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape broadcast failed."), return false);
    return true;
}

static const aclTensor* DequantizeAiCore(const aclTensor* x, const aclTensor* minRange,
                                           const aclTensor* maxRange, int64_t mode,
                                           const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(DequantizeAiCore, x, minRange, maxRange, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Dequantize,
        OP_INPUT(x, minRange, maxRange), OP_ATTR(mode), OP_OUTPUT(out));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "DequantizeAiCore failed."),
        return nullptr);
    return out;
}

const aclTensor* Dequantize(const aclTensor* x, const aclTensor* minRange,
                             const aclTensor* maxRange, int64_t mode,
                             aclOpExecutor* executor)
{
    Shape outShape;
    const aclTensor* out = nullptr;

    OP_CHECK(DequantizeInferShape(x->GetViewShape(), minRange->GetViewShape(), outShape),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Infer shape failed."), return nullptr);

    out = executor->AllocTensor(outShape, DataType::DT_FLOAT);

    OP_CHECK(IsAiCoreSupport(x),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return nullptr);

    return DequantizeAiCore(x, minRange, maxRange, mode, out, executor);
}

} // namespace l0op
