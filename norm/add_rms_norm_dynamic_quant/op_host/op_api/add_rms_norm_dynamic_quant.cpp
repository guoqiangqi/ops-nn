/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_rms_norm_dynamic_quant.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AddRmsNormDynamicQuant);

inline static const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_QUANT_OUT_NUM> AddRmsNormDynamicQuantAiCore(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smoothScale1Optional,
    const aclTensor* smoothScale2Optional, double epsilon, bool outQuant1Flag, bool outQuant2Flag, aclTensor* scale1Out,
    aclTensor* scale2Out, aclOpExecutor* executor)
{
    OP_LOGD("AddRmsNormDynamicQuant L0 Start.");

    bool hasScale1AndScale2 = (nullptr != smoothScale1Optional) && (nullptr != smoothScale2Optional);
    Shape dummyShape({1});

    L0_DFX(
        AddRmsNormDynamicQuantAiCore, x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, epsilon, outQuant1Flag,
        outQuant2Flag, scale1Out, scale2Out);
    OP_LOGD("AddRmsNormDynamicQuant L0_DFX.");

    auto y1Out = executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND);
    auto xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), op::Format::FORMAT_ND);
    auto y2Out = hasScale1AndScale2 ?
                     executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND) :
                     executor->AllocTensor(dummyShape, DataType::DT_INT8, op::Format::FORMAT_ND);

    OP_LOGD(
        "y1Out=[%s], y2Out=[%s], xOut=[%s].", op::ToString(y1Out->GetViewShape()).GetString(),
        op::ToString(y2Out->GetViewShape()).GetString(), op::ToString(xOut->GetViewShape()).GetString());

    ADD_TO_LAUNCHER_LIST_AICORE(
        AddRmsNormDynamicQuant, OP_INPUT(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, nullptr),
        OP_OUTPUT(y1Out, y2Out, xOut, scale1Out, scale2Out),
        OP_ATTR(static_cast<float>(epsilon), outQuant1Flag, outQuant2Flag));
    OP_LOGI("AddRmsNormDynamicQuant Launch finish.");

    return {y1Out, y2Out, xOut};
}

inline static const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_QUANT_OUT_NUM> AddRmsNormDynamicQuantWithBeta(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smoothScale1Optional,
    const aclTensor* smoothScale2Optional, const aclTensor* betaOptional, double epsilon, bool outQuant1Flag,
    bool outQuant2Flag, aclTensor* scale1Out, aclTensor* scale2Out, aclOpExecutor* executor)
{
    OP_LOGD("AddRmsNormDynamicQuantWithBeta L0 Start.");

    L0_DFX(
        AddRmsNormDynamicQuantWithBeta, x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, betaOptional,
        epsilon, outQuant1Flag, outQuant2Flag, scale1Out, scale2Out);
    OP_LOGD("AddRmsNormDynamicQuantWithBeta L0_DFX.");

    auto y1Out = executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND);
    auto xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), op::Format::FORMAT_ND);
    auto y2Out = executor->AllocTensor(x1->GetViewShape(), DataType::DT_INT8, op::Format::FORMAT_ND);

    OP_LOGD(
        "y1Out=[%s], y2Out=[%s], xOut=[%s].", op::ToString(y1Out->GetViewShape()).GetString(),
        op::ToString(y2Out->GetViewShape()).GetString(), op::ToString(xOut->GetViewShape()).GetString());

    ADD_TO_LAUNCHER_LIST_AICORE(
        AddRmsNormDynamicQuant, OP_INPUT(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, betaOptional),
        OP_OUTPUT(y1Out, y2Out, xOut, scale1Out, scale2Out),
        OP_ATTR(static_cast<float>(epsilon), outQuant1Flag, outQuant2Flag));
    OP_LOGI("AddRmsNormDynamicQuantWithBeta Launch finish.");

    return {y1Out, y2Out, xOut};
}

const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_QUANT_OUT_NUM> AddRmsNormDynamicQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smoothScale1Optional,
    const aclTensor* smoothScale2Optional, const aclTensor* betaOptional, double epsilon, bool outQuant1Flag,
    bool outQuant2Flag, aclTensor* scale1Out, aclTensor* scale2Out, aclOpExecutor* executor)
{
    bool hasBeta = nullptr != betaOptional;
    if (!hasBeta) {
        return AddRmsNormDynamicQuantAiCore(
            x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, epsilon, outQuant1Flag, outQuant2Flag, scale1Out,
            scale2Out, executor);
    } else {
        return AddRmsNormDynamicQuantWithBeta(
            x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, betaOptional, epsilon, outQuant1Flag,
            outQuant2Flag, scale1Out, scale2Out, executor);
    }
}
} // namespace l0op
