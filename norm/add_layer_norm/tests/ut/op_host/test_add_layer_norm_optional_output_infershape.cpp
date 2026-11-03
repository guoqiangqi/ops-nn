/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <tuple>
#include "infershape_test_util.h"
#include "ut_op_common.h"

class AddLayerNormOptionalOutputInferShape : public testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(AddLayerNormOptionalOutputInferShape, conditional_x_output)
{
    const auto [additionalOutput, hasX] = GetParam();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape input = {{32, 128}, {32, 128}};
    gert::StorageShape gamma = {{128}, {128}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, hasX ? 4 : 3)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&input, &input, &gamma, &gamma})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5)},
                                  {"additional_output", Ops::NN::AnyValue::CreateFrom<bool>(additionalOutput)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto expected = additionalOutput && !hasX ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
    ASSERT_EQ(impl->infer_shape(context), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(*context->GetOutputShape(0), input.GetStorageShape());
        EXPECT_EQ(*context->GetOutputShape(1), gert::Shape({32, 1}));
        EXPECT_EQ(*context->GetOutputShape(2), gert::Shape({32, 1}));
        if (hasX) {
            EXPECT_EQ(*context->GetOutputShape(3), input.GetStorageShape());
        }
    }
}

INSTANTIATE_TEST_SUITE_P(OptionalX, AddLayerNormOptionalOutputInferShape,
                         testing::Combine(testing::Bool(), testing::Bool()));

TEST(AddLayerNormOptionalOutputInferDataType, optional_x_mixed_inputs)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (bool hasX : {false, true}) {
        ge::DataType x1 = ge::DT_FLOAT16, x2 = ge::DT_FLOAT;
        ge::DataType y = ge::DT_UNDEFINED, mean = ge::DT_UNDEFINED, rstd = ge::DT_UNDEFINED;
        ge::DataType x = ge::DT_UNDEFINED;
        std::vector<void*> outputs = {&y, &mean, &rstd};
        if (hasX) {
            outputs.push_back(&x);
        }
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(4)
                          .NodeIoNum(4, hasX ? 4 : 3)
                          .InputDataTypes({&x1, &x2, &x2, &x2})
                          .OutputDataTypes(outputs)
                          .Build();
        auto* context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
        if (hasX) {
            EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT);
        }
    }
}
