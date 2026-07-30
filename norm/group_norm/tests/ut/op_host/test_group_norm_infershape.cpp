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
#include "../../../op_graph/group_norm_proto.h"

class GroupNormInferShapeTest : public testing::Test {};

TEST_F(GroupNormInferShapeTest, StaticShape)
{
    ge::op::GroupNorm op;
    op.UpdateInputDesc("x", create_desc({8, 16, 15, 15}, ge::DT_FLOAT16));
    op.SetAttr("num_groups", 8);

    Runtime2TestParam param{{"num_groups"}};
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("y").GetShape().GetDims(), (std::vector<int64_t>{8, 16, 15, 15}));
    EXPECT_EQ(op.GetOutputDesc("mean").GetShape().GetDims(), (std::vector<int64_t>{8, 8}));
    EXPECT_EQ(op.GetOutputDesc("variance").GetShape().GetDims(), (std::vector<int64_t>{8, 8}));
}

TEST_F(GroupNormInferShapeTest, DynamicShape)
{
    ge::op::GroupNorm op;
    op.UpdateInputDesc("x", create_desc({-1, -1, -1, -1}, ge::DT_FLOAT));
    op.SetAttr("num_groups", 8);

    Runtime2TestParam param{{"num_groups"}};
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("y").GetShape().GetDims(), (std::vector<int64_t>{-1, -1, -1, -1}));
    EXPECT_EQ(op.GetOutputDesc("mean").GetShape().GetDims(), (std::vector<int64_t>{-1, 8}));
    EXPECT_EQ(op.GetOutputDesc("variance").GetShape().GetDims(), (std::vector<int64_t>{-1, 8}));
}

TEST_F(GroupNormInferShapeTest, UnknownRank)
{
    ge::op::GroupNorm op;
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.SetAttr("num_groups", 8);

    Runtime2TestParam param{{"num_groups"}};
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("y").GetShape().GetDims(), (std::vector<int64_t>{-2}));
    EXPECT_EQ(op.GetOutputDesc("mean").GetShape().GetDims(), (std::vector<int64_t>{-2}));
    EXPECT_EQ(op.GetOutputDesc("variance").GetShape().GetDims(), (std::vector<int64_t>{-2}));
}

TEST_F(GroupNormInferShapeTest, OutputDtypeFollowsX)
{
    ge::op::GroupNorm op;
    op.UpdateInputDesc("x", create_desc({1, 128, 8, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({128}, ge::DT_FLOAT));

    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("y").GetDataType(), ge::DT_FLOAT16);
    EXPECT_EQ(op.GetOutputDesc("mean").GetDataType(), ge::DT_FLOAT16);
    EXPECT_EQ(op.GetOutputDesc("variance").GetDataType(), ge::DT_FLOAT16);
}

TEST_F(GroupNormInferShapeTest, Bfloat16OutputDtypeFollowsX)
{
    ge::op::GroupNorm op;
    op.UpdateInputDesc("x", create_desc({1, 128, 8, 8}, ge::DT_BF16));
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({128}, ge::DT_FLOAT));

    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("y").GetDataType(), ge::DT_BF16);
    EXPECT_EQ(op.GetOutputDesc("mean").GetDataType(), ge::DT_BF16);
    EXPECT_EQ(op.GetOutputDesc("variance").GetDataType(), ge::DT_BF16);
}
