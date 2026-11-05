/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataType4FusedBiasLeakyReluGrad(gert::InferDataTypeContext* context);
} // namespace ops

class FusedBiasLeakyReluGradInferDataTypeTest : public testing::Test {
protected:
    static auto BuildContext(ge::DataType yGradDtype, ge::DataType featuresDtype)
    {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("FusedBiasLeakyReluGrad").OpName("fused_bias_leaky_relu_grad_dtype").IONum(2, 1);
        builder.InputTensorDesc(0, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED);
        return holder;
    }
};

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, SupportsFloatAndFloat16)
{
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        auto yGradDtype = dtype;
        auto featuresDtype = dtype;
        auto holder = BuildContext(yGradDtype, featuresDtype);
        auto* context = holder.GetContext();

        ASSERT_NE(context, nullptr);
        EXPECT_EQ(ops::InferDataType4FusedBiasLeakyReluGrad(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsDouble)
{
    auto yGradDtype = ge::DT_DOUBLE;
    auto featuresDtype = ge::DT_DOUBLE;
    auto holder = BuildContext(yGradDtype, featuresDtype);
    auto* context = holder.GetContext();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataType4FusedBiasLeakyReluGrad(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsMismatchedInputTypes)
{
    auto yGradDtype = ge::DT_FLOAT;
    auto featuresDtype = ge::DT_FLOAT16;
    auto holder = BuildContext(yGradDtype, featuresDtype);
    auto* context = holder.GetContext();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataType4FusedBiasLeakyReluGrad(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}
