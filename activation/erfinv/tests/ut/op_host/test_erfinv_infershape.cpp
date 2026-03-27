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
#include <vector>
#include "elewise_calculation_ops.h"
#include "op_proto_test_util.h"
#include "common/utils/ut_op_common.h"

class ErfinvTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "erfinv test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "erfinv test TearDown" << std::endl;
    }
};

TEST_F(ErfinvTest, erfinv_test_case_1)
{
    ge::op::Erfinv erfinv_op;
    ge::TensorDesc tensorDesc;
    ge::Shape shape({10, 8, 6});
    tensorDesc.SetDataType(ge::DT_FLOAT);
    tensorDesc.SetShape(shape);
    tensorDesc.SetOriginShape(shape);

    erfinv_op.UpdateInputDesc("input_x", tensorDesc);

    auto status = erfinv_op.VerifyAllAttr(true);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    auto ret = erfinv_op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    auto output_desc = erfinv_op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
    std::vector<int64_t> expected_output_shape = {10, 8, 6};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ErfinvTest, erfinv_infershape_test_1)
{
    ge::op::Erfinv op;
    op.UpdateInputDesc(
        "input_x", create_desc_shape_range(
                       {10, 8, 6}, ge::DT_FLOAT, ge::FORMAT_ND, {10, 8, 6}, ge::FORMAT_ND, {{10, 10}, {8, 8}, {6, 6}}));
    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
    std::vector<int64_t> expected_output_shape = {10, 8, 6};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ErfinvTest, erfinv_infershape_test_2)
{
    ge::op::Erfinv op;
    op.UpdateInputDesc(
        "input_x", create_desc_shape_range(
                       {3, 4, 5, 6, -1}, ge::DT_FLOAT, ge::FORMAT_ND, {3, 4, 5, 6, -1}, ge::FORMAT_ND,
                       {{3, 3}, {4, 4}, {5, 5}, {6, 6}, {3, 8}}));
    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
    std::vector<int64_t> expected_output_shape = {3, 4, 5, 6, -1};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ErfinvTest, erfinv_infershape_test_3)
{
    ge::op::Erfinv op;
    op.UpdateInputDesc(
        "input_x", create_desc_shape_range({-1}, ge::DT_FLOAT, ge::FORMAT_ND, {-1}, ge::FORMAT_ND, {{1, 55}}));
    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
    std::vector<int64_t> expected_output_shape = {-1};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    output_desc = op.GetOutputDesc("output_y");
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}
