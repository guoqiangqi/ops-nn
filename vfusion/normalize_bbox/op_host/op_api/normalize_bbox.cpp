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
 * \file normalize_bbox.cpp
 * \brief ACLNN L0 API implementation for NormalizeBBox.
 *
 * Flow: alloc y (shape/dtype == boxes) -> IsAiCoreSupport -> AiCore launch (NormalizeBBox kernel).
 * reversed_box bool attr threaded to the launcher (matches def.cpp .Attr("reversed_box").Bool()).
 */

#include "normalize_bbox.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(NormalizeBBox);

// boxes/y supported dtypes on Ascend950/arch35 (spec: fp16, fp32, bf16). shape_hw is fixed int32.
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// Decide AiCore eligibility: platform arch + boxes dtype.
static bool IsAiCoreSupport(const aclTensor* boxes)
{
    OP_CHECK(CheckType(boxes->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "NormalizeBBox not supported: boxes dtype=%d. Supported: FLOAT, FLOAT16, BFLOAT16.",
                     static_cast<int>(boxes->GetDataType())),
             return false);
    return true;
}

// AiCore launch. y shape/dtype already == boxes (InferShape rule). reversed_box passed as bool attr.
static const aclTensor* NormalizeBBoxAiCore(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox,
                                            const aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(NormalizeBBoxAiCore, boxes, shapeHw, reversedBox, y);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(NormalizeBBox, OP_INPUT(boxes, shapeHw), OP_OUTPUT(y),
                                           OP_ATTR(reversedBox));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "NormalizeBBoxAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return y;
}

const aclTensor* NormalizeBBox(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox,
                               aclOpExecutor* executor)
{
    // y = boxes (identical shape/dtype/format), per spec outputs[y].shape_rule / dtype_rule.
    auto y = executor->AllocTensor(boxes->GetViewShape(), boxes->GetDataType(), boxes->GetStorageFormat());
    OP_CHECK(y != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "NormalizeBBox AllocTensor failed."), return nullptr);

    OP_CHECK(IsAiCoreSupport(boxes),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "NormalizeBBox IsAiCoreSupport check failed."),
             return nullptr);

    return NormalizeBBoxAiCore(boxes, shapeHw, reversedBox, y, executor);
}
} // namespace l0op
