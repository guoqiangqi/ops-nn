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
 * \file test_cla_gate_backward_infershape.cpp
 * \brief cla_gate_backward infershape UT
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/cla_gate_backward_proto.h"

class ClaGateBackwardInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClaGateBackwardInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ClaGateBackwardInfershape TearDown" << std::endl; }
};

TEST_F(ClaGateBackwardInfershape, cla_gate_backward_infer_shape_tnd)
{
    ge::op::ClaGateBackward op;
    op.UpdateInputDesc("grad_merged", create_desc({8, 64, 256}, ge::DT_BF16));
    op.UpdateInputDesc("global_attn", create_desc({8, 64, 256}, ge::DT_BF16));
    op.UpdateInputDesc("local_attn", create_desc({8, 64, 256}, ge::DT_BF16));
    op.UpdateInputDesc("global_gate_logits", create_desc({8, 64}, ge::DT_BF16));
    op.UpdateInputDesc("local_gate_logits", create_desc({8, 64}, ge::DT_BF16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), (std::vector<int64_t>{8, 64, 256}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), (std::vector<int64_t>{8, 64, 256}));
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), (std::vector<int64_t>{8, 64}));
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), (std::vector<int64_t>{8, 64}));
}

TEST_F(ClaGateBackwardInfershape, cla_gate_backward_infer_shape_view_2d_grad)
{
    // grad_merged 传 [T, N*D] 等价 view：分支梯度输出与输入同 shape
    ge::op::ClaGateBackward op;
    op.UpdateInputDesc("grad_merged", create_desc({8, 16384}, ge::DT_FLOAT16));
    op.UpdateInputDesc("global_attn", create_desc({8, 64, 256}, ge::DT_FLOAT16));
    op.UpdateInputDesc("local_attn", create_desc({8, 64, 256}, ge::DT_FLOAT16));
    op.UpdateInputDesc("global_gate_logits", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("local_gate_logits", create_desc({8, 64}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), (std::vector<int64_t>{8, 16384}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), (std::vector<int64_t>{8, 16384}));
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), (std::vector<int64_t>{8, 64}));
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), (std::vector<int64_t>{8, 64}));
}

TEST_F(ClaGateBackwardInfershape, cla_gate_backward_infer_shape_dynamic)
{
    ge::op::ClaGateBackward op;
    op.UpdateInputDesc("grad_merged", create_desc({-1, -1, -1}, ge::DT_BF16));
    op.UpdateInputDesc("global_attn", create_desc({-1, -1, -1}, ge::DT_BF16));
    op.UpdateInputDesc("local_attn", create_desc({-1, -1, -1}, ge::DT_BF16));
    op.UpdateInputDesc("global_gate_logits", create_desc({-1, -1}, ge::DT_BF16));
    op.UpdateInputDesc("local_gate_logits", create_desc({-1, -1}, ge::DT_BF16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), (std::vector<int64_t>{-1, -1, -1}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), (std::vector<int64_t>{-1, -1, -1}));
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), (std::vector<int64_t>{-1, -1}));
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), (std::vector<int64_t>{-1, -1}));
}
