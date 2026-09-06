/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_in_training_update_grad_gamma_beta_infershape.cpp
 * \brief InferShape UT for INTrainingUpdateGradGammaBeta.
 *
 * InferDataType is graph-only and is linked into the graph plugin, not the op_host UT target. Dynamic GEIR tests
 * provide its end-to-end coverage.
 */

#include <vector>
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/in_training_update_grad_gamma_beta_proto.h"
#include "ut_op_common.h"

namespace {
class INTrainingUpdateGradGammaBetaInferTest : public testing::Test {};

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_rejects_null_context)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("INTrainingUpdateGradGammaBeta");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    EXPECT_EQ(opImpl->infer_shape(nullptr), ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_reduces_axis_zero_with_keepdims)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    const std::vector<int64_t> expectedShape{1, 2, 3, 5, 7, 16};
    const auto desc = create_desc_with_ori({4, 2, 3, 5, 7, 16}, ge::DT_FLOAT, ge::FORMAT_NDC1HWC0, {4, 2, 3, 5, 7, 16},
                                           ge::FORMAT_NDC1HWC0);
    op.UpdateInputDesc("res_gamma", desc);
    op.UpdateInputDesc("res_beta", desc);

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("pd_gamma").GetShape().GetDims(), expectedShape);
    EXPECT_EQ(op.GetOutputDescByName("pd_beta").GetShape().GetDims(), expectedShape);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_supports_public_rank_four)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    const auto desc = create_desc_with_ori({13, 3, 5, 7}, ge::DT_FLOAT, ge::FORMAT_NCHW, {13, 3, 5, 7},
                                           ge::FORMAT_NCHW);
    op.UpdateInputDesc("res_gamma", desc);
    op.UpdateInputDesc("res_beta", desc);

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    const std::vector<int64_t> expectedShape{1, 3, 5, 7};
    EXPECT_EQ(op.GetOutputDescByName("pd_gamma").GetShape().GetDims(), expectedShape);
    EXPECT_EQ(op.GetOutputDescByName("pd_beta").GetShape().GetDims(), expectedShape);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_sets_dynamic_axis_zero_to_one)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    const std::vector<int64_t> expectedShape{1, 2, 3, 5, 7, 16};
    op.UpdateInputDesc("res_gamma", create_desc({-1, 2, 3, 5, 7, 16}, ge::DT_FLOAT));
    op.UpdateInputDesc("res_beta", create_desc({-1, 2, 3, 5, 7, 16}, ge::DT_FLOAT));

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expectedShape);
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), expectedShape);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_preserves_unknown_rank)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    op.UpdateInputDesc("res_gamma", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("res_beta", create_desc({-2}, ge::DT_FLOAT));

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    const std::vector<int64_t> expectedShape{-2};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expectedShape);
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), expectedShape);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_uses_known_peer_when_one_rank_is_unknown)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    op.UpdateInputDesc("res_gamma", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("res_beta", create_desc({7, 2, 3, 5}, ge::DT_FLOAT));

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    const std::vector<int64_t> expectedShape{1, 2, 3, 5};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expectedShape);
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), expectedShape);
}

TEST_F(INTrainingUpdateGradGammaBetaInferTest, infer_shape_rejects_invalid_rank_zero_and_mismatch)
{
    Runtime2TestParam param;
    {
        ge::op::INTrainingUpdateGradGammaBeta op;
        const auto desc = create_desc({2, 3, 4}, ge::DT_FLOAT);
        op.UpdateInputDesc("res_gamma", desc);
        op.UpdateInputDesc("res_beta", desc);
        EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
    }
    {
        ge::op::INTrainingUpdateGradGammaBeta op;
        const auto desc = create_desc({2, 3, 0, 5}, ge::DT_FLOAT);
        op.UpdateInputDesc("res_gamma", desc);
        op.UpdateInputDesc("res_beta", desc);
        EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
    }

    ge::op::INTrainingUpdateGradGammaBeta mismatchOp;
    mismatchOp.UpdateInputDesc("res_gamma", create_desc({2, 3, 4, 5}, ge::DT_FLOAT));
    mismatchOp.UpdateInputDesc("res_beta", create_desc({2, 3, 4, 6}, ge::DT_FLOAT));
    EXPECT_EQ(InferShapeTest(mismatchOp, param), ge::GRAPH_FAILED);
}

} // namespace
