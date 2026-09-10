/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataType4ApplyCenteredRMSProp(gert::InferDataTypeContext* context);
}

namespace {
void CheckInferDataType(std::array<ge::DataType, 9> inputs, ge::graphStatus expectedStatus)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("ApplyCenteredRMSProp").OpName("dtype_check").IONum(9, 1);
    for (size_t idx = 0; idx < inputs.size(); ++idx) {
        builder.InputTensorDesc(idx, inputs[idx], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4ApplyCenteredRMSProp(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetOutputDataType(0), inputs[0]);
    }
}
} // namespace

TEST(ApplyCenteredRMSPropGraphInfer, SupportedHomogeneousDtypes)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        std::array<ge::DataType, 9> inputs;
        inputs.fill(dtype);
        CheckInferDataType(inputs, ge::GRAPH_SUCCESS);
    }
}

TEST(ApplyCenteredRMSPropGraphInfer, RejectsMixedDtypeAtEveryInput)
{
    for (size_t idx = 0; idx < 9; ++idx) {
        SCOPED_TRACE(idx);
        std::array<ge::DataType, 9> inputs;
        inputs.fill(ge::DT_FLOAT);
        inputs[idx] = ge::DT_FLOAT16;
        CheckInferDataType(inputs, ge::GRAPH_FAILED);
    }
}

TEST(ApplyCenteredRMSPropGraphInfer, RejectsUnsupportedDtypeAtEveryInput)
{
    for (size_t idx = 0; idx < 9; ++idx) {
        SCOPED_TRACE(idx);
        std::array<ge::DataType, 9> inputs;
        inputs.fill(ge::DT_FLOAT);
        inputs[idx] = ge::DT_INT32;
        CheckInferDataType(inputs, ge::GRAPH_FAILED);
    }
}
