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
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
class ConfidenceHeadFusedInferShape : public testing::Test {
protected:
    void CheckShape(gert::StorageShape hidden, gert::StorageShape weight, gert::StorageShape* markov,
                    gert::StorageShape* temperature, gert::StorageShape* bias,
                    const std::vector<int64_t>& expectedShape, ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS)
    {
        const auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ConfidenceHeadFused");
        ASSERT_NE(impl, nullptr);
        ASSERT_NE(impl->infer_shape, nullptr);

        std::vector<gert::StorageShape*> inputs{&hidden, &weight};
        std::vector<uint32_t> instances{1, 1};
        for (auto optional : {markov, temperature, bias}) {
            instances.push_back(optional != nullptr ? 1 : 0);
            if (optional != nullptr) {
                inputs.push_back(optional);
            }
        }
        gert::StorageShape output = {{}, {}};
        gert::InferShapeContextFaker faker;
        faker.SetOpType("ConfidenceHeadFused")
            .NodeIoNum(inputs.size(), 1)
            .IrInstanceNum(instances, {1})
            .InputShapes(inputs)
            .OutputShapes({&output})
            .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto dtype = inputs[i] == temperature || inputs[i] == bias ? ge::DT_FLOAT : ge::DT_BF16;
            faker.NodeInputTd(static_cast<int32_t>(i), dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = faker.Build();
        auto context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_shape(context), expectedStatus);
        if (expectedStatus == ge::GRAPH_SUCCESS) {
            const auto out = context->GetOutputShape(0);
            ASSERT_NE(out, nullptr);
            ASSERT_EQ(out->GetDimNum(), expectedShape.size());
            for (size_t i = 0; i < expectedShape.size(); ++i) {
                EXPECT_EQ(out->GetDim(i), expectedShape[i]);
            }
        }
    }
};

TEST_F(ConfidenceHeadFusedInferShape, hidden_2d_without_optional_inputs)
{
    CheckShape({{129, 64}, {129, 64}}, {{64}, {64}}, nullptr, nullptr, nullptr, {129});
}

TEST_F(ConfidenceHeadFusedInferShape, hidden_3d_with_optional_inputs)
{
    gert::StorageShape markov = {{2, 129, 17}, {2, 129, 17}};
    gert::StorageShape temperature = {{1}, {1}};
    gert::StorageShape bias = {{129}, {129}};
    CheckShape({{2, 129, 31}, {2, 129, 31}}, {{48}, {48}}, &markov, &temperature, &bias, {2, 129});
}

TEST_F(ConfidenceHeadFusedInferShape, bias_without_markov_or_temperature)
{
    gert::StorageShape bias = {{129}, {129}};
    CheckShape({{2, 129, 64}, {2, 129, 64}}, {{64}, {64}}, nullptr, nullptr, &bias, {2, 129});
}

TEST_F(ConfidenceHeadFusedInferShape, dynamic_shape)
{
    CheckShape({{-1, 64}, {-1, 64}}, {{64}, {64}}, nullptr, nullptr, nullptr, {-1});
    CheckShape({{-2}, {-2}}, {{64}, {64}}, nullptr, nullptr, nullptr, {-2});
}

TEST_F(ConfidenceHeadFusedInferShape, invalid_hidden_rank)
{
    CheckShape({{64}, {64}}, {{64}, {64}}, nullptr, nullptr, nullptr, {}, ge::GRAPH_FAILED);
}

TEST_F(ConfidenceHeadFusedInferShape, invalid_weight_length)
{
    CheckShape({{129, 64}, {129, 64}}, {{65}, {65}}, nullptr, nullptr, nullptr, {}, ge::GRAPH_FAILED);
}

TEST_F(ConfidenceHeadFusedInferShape, invalid_markov_leading_dimensions)
{
    gert::StorageShape markov = {{2, 128, 16}, {2, 128, 16}};
    CheckShape({{2, 129, 64}, {2, 129, 64}}, {{80}, {80}}, &markov, nullptr, nullptr, {}, ge::GRAPH_FAILED);
}

TEST_F(ConfidenceHeadFusedInferShape, invalid_bias_length)
{
    gert::StorageShape bias = {{128}, {128}};
    CheckShape({{129, 64}, {129, 64}}, {{64}, {64}}, nullptr, nullptr, &bias, {}, ge::GRAPH_FAILED);
}

TEST_F(ConfidenceHeadFusedInferShape, invalid_temperature_shape)
{
    gert::StorageShape temperature = {{2}, {2}};
    CheckShape({{129, 64}, {129, 64}}, {{64}, {64}}, nullptr, &temperature, nullptr, {}, ge::GRAPH_FAILED);
}

TEST_F(ConfidenceHeadFusedInferShape, output_dtype_is_fp32)
{
    const auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ConfidenceHeadFused");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        auto holder = gert::InferDataTypeContextFaker()
                          .SetOpType("ConfidenceHeadFused")
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1, 0, 0, 0}, {1})
                          .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    }
}
} // namespace
