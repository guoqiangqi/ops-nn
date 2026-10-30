/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>

#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForINInferV2(gert::InferDataTypeContext* context);
}

namespace {
void CheckDataTypes(const std::vector<uint32_t>& inputInstances, const std::vector<uint32_t>& outputInstances,
                    const std::vector<ge::DataType>& inputs, const std::vector<ge::DataType>& expected,
                    ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("INInferV2").OpName("in_infer_v2_dtype").IONum(inputs.size(), expected.size());
    builder.IOInstanceNum(inputInstances, outputInstances);
    for (size_t i = 0; i < inputs.size(); ++i) {
        builder.InputTensorDesc(i, inputs[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForINInferV2(context), status);
    if (status == ge::GRAPH_SUCCESS) {
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(context->GetOutputDataType(i), expected[i]);
        }
    }
}
} // namespace

TEST(INInferV2GraphInfer, CopiesThreeDeclaredDtypes)
{
    for (auto type : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        CheckDataTypes({1, 1, 1, 1, 1}, {1, 1, 1}, {type, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                       {type, ge::DT_FLOAT, ge::DT_FLOAT});
    }
}

TEST(INInferV2GraphInfer, RejectsNullContext) { EXPECT_EQ(ops::InferDataTypeForINInferV2(nullptr), ge::GRAPH_FAILED); }
