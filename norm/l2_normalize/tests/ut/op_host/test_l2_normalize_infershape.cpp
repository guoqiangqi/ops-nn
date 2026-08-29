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
 * \file test_l2_normalize_infershape.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "graph/operator_reg.h"
#include "op_graph/op_nn_proto_extend.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

class L2NormalizeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2Normalize Proto Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2Normalize Proto Test TearDown" << std::endl; }
};

TEST_F(L2NormalizeTest, l2_normalize_infer_shape_test1)
{
    ge::op::L2Normalize op;

    ge::DataType dtype = ge::DT_FLOAT;
    ge::Format format = ge::FORMAT_ND;

    auto input_tensor = create_desc_with_ori({32, 512}, dtype, format, {32, 512}, format);
    op.UpdateInputDesc("x", input_tensor);

    op.SetAttr("axis", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"axis", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetShape().GetDimNum(), 2);
    EXPECT_EQ(output_desc.GetShape().GetDim(0), 32);
    EXPECT_EQ(output_desc.GetShape().GetDim(1), 512);
}

// 4D 输入同样整体透传（axis 不影响输出 shape，keepdims 归约后广播回全形）。
TEST_F(L2NormalizeTest, l2_normalize_infer_shape_4d)
{
    ge::op::L2Normalize op;
    op.UpdateInputDesc(
        "x", create_desc_with_ori({2, 16, 4, 4}, ge::DT_FLOAT16, ge::FORMAT_ND, {2, 16, 4, 4}, ge::FORMAT_ND));
    op.SetAttr("axis", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"axis", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    std::vector<int64_t> expected{2, 16, 4, 4};
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), expected);
}

// -1 动态维透传。
TEST_F(L2NormalizeTest, l2_normalize_infer_shape_dynamic_dim)
{
    ge::op::L2Normalize op;
    op.UpdateInputDesc("x", create_desc({-1, 512}, ge::DT_FLOAT));
    op.SetAttr("axis", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"axis", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    std::vector<int64_t> expected{-1, 512};
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), expected);
}
