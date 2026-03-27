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
#include "util/util.h"

using namespace ge;

class MishTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MishTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MishTest TearDown" << std::endl;
    }
};

TEST_F(MishTest, mish_infershape_test_success)
{
    ge::op::Mish op;
    op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT));

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("y");
    std::vector<int64_t> expected_output_shape = {3, 1, 5};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(MishTest, mish_infershape_fp16_test_success)
{
    ge::op::Mish op;
    op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT16));

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("y");
    std::vector<int64_t> expected_output_shape = {3, 1, 5};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(MishTest, mish_dynamic_infershape_sucsess)
{
    ge::op::Mish op;
    op.UpdateInputDesc("x", create_desc({3, -1, 5}, ge::DT_FLOAT));

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("y");
    std::vector<int64_t> expected_output_shape = {3, -1, 5};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
    EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
}

TEST_F(MishTest, mish_empty_tensor_test_sucsess)
{
    ge::op::Mish op;
    op.UpdateInputDesc("x", create_desc({3, 0, 5}, ge::DT_FLOAT));

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDesc("y");
    std::vector<int64_t> expected_output_shape = {3, 0, 5};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}
