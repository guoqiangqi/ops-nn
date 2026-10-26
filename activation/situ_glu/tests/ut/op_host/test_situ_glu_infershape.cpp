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
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_graph/situ_glu_proto.h"

class SituGluTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluTest Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SituGluTest Proto Test TearDown" << std::endl; }
};

TEST_F(SituGluTest, SituGlu_infershape_fp16_legal_input)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({8, 128, 4096}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {8, 128, 2048};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluTest, SituGlu_infershape_fp32_2d_input)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({4, 8}, ge::DT_FLOAT));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 4};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluTest, SituGlu_infershape_bf16_input)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({16, 6}, ge::DT_BF16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {16, 3};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluTest, SituGlu_infershape_dynamic_input)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({-1, -1}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluTest, SituGlu_infershape_illegal_odd_dim)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({1, 3}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(SituGluTest, SituGlu_infershape_illegal_dim_out_of_range)
{
    ge::op::SituGlu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", 2);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(SituGluTest, SituGlu_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SituGlu"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("SituGlu")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType output_ref = ge::DT_FLOAT16;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref})
                                  .OutputDataTypes({&output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
    }
}
