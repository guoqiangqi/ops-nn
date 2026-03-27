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
#include <iostream>
#include "op_proto_test_util.h"
#include "nonlinear_fuc_ops.h"
#include "common/utils/ut_op_common.h"
#include "array_ops.h"
#include "util/util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"

using namespace ge;

class PreluTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "prelu Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "prelu Proto Test TearDown" << std::endl;
    }
};

TEST_F(PreluTest, prelu_infershape_diff_test)
{
    ge::op::PRelu op;
    std::vector<std::pair<int64_t, int64_t>> shape_range = {{2, 100}};
    auto tensor_desc = create_desc_shape_range({-1}, ge::DT_FLOAT16, ge::FORMAT_ND, {64}, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", tensor_desc);
    op.UpdateInputDesc("weight", tensor_desc);

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_y_desc = op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetDataType(), ge::DT_FLOAT16);
    std::vector<int64_t> expected_output_shape = {-1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
    std::vector<std::pair<int64_t, int64_t>> output_shape_range;
    EXPECT_EQ(output_y_desc.GetShapeRange(output_shape_range), ge::GRAPH_SUCCESS);
    std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{2, 100}};
    EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(PreluTest, prelu_infershape_test_r2_1)
{
    ge::op::PRelu op;
    auto tensor_desc = create_desc({4, 3, 4}, ge::DT_FLOAT16);
    op.UpdateInputDesc("x", tensor_desc);
    op.UpdateInputDesc("weight", tensor_desc);

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_y_desc = op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetDataType(), ge::DT_FLOAT16);
    std::vector<int64_t> expected_output_shape = {4, 3, 4};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    auto output0_desc = op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

static ge::Operator BuildGraph4InferAxisType(
    const std::initializer_list<int64_t>& dims1, const std::initializer_list<int64_t>& dims2, const ge::Format& format,
    const ge::DataType& dataType)
{
    auto apply_op = op::PRelu("PRelu");
    TENSOR_INPUT_WITH_SHAPE(apply_op, x, dims1, dataType, format, {});
    TENSOR_INPUT_WITH_SHAPE(apply_op, weight, dims2, dataType, format, {});
    apply_op.InferShapeAndType();
    return apply_op;
}

TEST_F(PreluTest, infer_axis_type_with_input_dim_num_great_than_1)
{
    auto op1 = BuildGraph4InferAxisType({-1, -1}, {-1, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

    ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("PRelu");
    EXPECT_NE(infer_func, nullptr);

    std::vector<ge::AxisTypeInfo> infos;
    const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
    EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

    std::vector<ge::AxisTypeInfo> expect_infos = {
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {0}})
            .AddInputCutInfo({1, {0}})
            .AddOutputCutInfo({0, {0}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {1}})
            .AddInputCutInfo({1, {1}})
            .AddOutputCutInfo({0, {1}})
            .Build(),
    };

    EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(PreluTest, infer_axis_type_case2)
{
    auto op1 = BuildGraph4InferAxisType({-1, -1, -1, -1}, {-1, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

    ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("PRelu");
    EXPECT_NE(infer_func, nullptr);

    std::vector<ge::AxisTypeInfo> infos;
    const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
    EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

    std::vector<ge::AxisTypeInfo> expect_infos = {
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {0}})
            .AddOutputCutInfo({0, {0}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {1}})
            .AddOutputCutInfo({0, {1}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {2}})
            .AddInputCutInfo({1, {0}})
            .AddOutputCutInfo({0, {2}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {3}})
            .AddInputCutInfo({1, {1}})
            .AddOutputCutInfo({0, {3}})
            .Build(),
    };

    EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(PreluTest, infer_axis_type_case3)
{
    auto op1 = BuildGraph4InferAxisType({-1, -1, -1, -1}, {}, ge::FORMAT_ND, ge::DT_FLOAT16);

    ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("PRelu");
    EXPECT_NE(infer_func, nullptr);

    std::vector<ge::AxisTypeInfo> infos;
    const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
    EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

    std::vector<ge::AxisTypeInfo> expect_infos = {
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {0}})
            .AddOutputCutInfo({0, {0}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {1}})
            .AddOutputCutInfo({0, {1}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {2}})
            .AddOutputCutInfo({0, {2}})
            .Build(),
        ge::AxisTypeInfoBuilder()
            .AxisType(ge::AxisType::ELEMENTWISE)
            .AddInputCutInfo({0, {3}})
            .AddOutputCutInfo({0, {3}})
            .Build(),
    };

    EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}