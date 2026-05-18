/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_layer_norm_quant_v2.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AddLayerNormQuantV2);

const std::array<aclTensor*, ADD_LAYER_NORM_QUANT_V2_OUT_NUM> AddLayerNormQuantV2(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* betaOptional,
    const aclTensor* biasOptional, const aclTensor* scales1, const aclTensor* scales2Optional,
    const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    double epsilon, bool divMode, aclOpExecutor* executor)
{
    OP_LOGI("AddLayerNormQuantV2 L0 Start.");
    bool isDual = (nullptr != scales2Optional);
    Shape dummyShape({1});

    L0_DFX(AddLayerNormQuantV2, x1, x2, gamma, betaOptional, biasOptional, scales1, scales2Optional,
           zeroPoints1Optional, zeroPoints2Optional, epsilon, divMode);

    OP_LOGI("AddLayerNormQuantV2 L0_DFX.");

    auto y1Out = executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND);
    auto y2Out = (isDual) ? executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND) :
                            executor->AllocTensor(dummyShape, DataType::DT_INT8, op::Format::FORMAT_ND);
    auto xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), op::Format::FORMAT_ND);
    auto layernormResOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), op::Format::FORMAT_ND);
    auto outScales1Out = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto outScales2Out = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, op::Format::FORMAT_ND);

    OP_LOGI("AddLayerNormQuantV2 alloc out.");

    OP_LOGI(
        "y1Out=[%s], y2Out=[%s], xOut=[%s], layernormResOut=[%s], outScales1Out=[%s], outScales2Out=[%s].",
        op::ToString(y1Out->GetViewShape()).GetString(), op::ToString(y2Out->GetViewShape()).GetString(),
        op::ToString(xOut->GetViewShape()).GetString(), op::ToString(layernormResOut->GetViewShape()).GetString(),
        op::ToString(outScales1Out->GetViewShape()).GetString(), op::ToString(outScales2Out->GetViewShape()).GetString());

    ADD_TO_LAUNCHER_LIST_AICORE(
        AddLayerNormQuantV2,
        OP_INPUT(x1, x2, gamma, betaOptional, biasOptional, scales1, scales2Optional, zeroPoints1Optional,
                 zeroPoints2Optional),
        OP_OUTPUT(y1Out, y2Out, xOut, layernormResOut, outScales1Out, outScales2Out),
        OP_ATTR(static_cast<float>(epsilon), divMode));

    OP_LOGI("AddLayerNormQuantV2 Launch finish.");

    return {y1Out, y2Out, xOut, layernormResOut, outScales1Out, outScales2Out};
}

} // namespace l0op