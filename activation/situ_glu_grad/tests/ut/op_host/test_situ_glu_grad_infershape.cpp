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
#include "../../../op_graph/situ_glu_grad_proto.h"

class SituGluGradTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluGradTest Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SituGluGradTest Proto Test TearDown" << std::endl; }
};

TEST_F(SituGluGradTest, SituGluGrad_infershape_fp16_legal_input)
{
    ge::op::SituGluGrad op;
    op.UpdateInputDesc("grad_y", create_desc({8, 128, 2048}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({8, 128, 4096}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_grad_x_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {8, 128, 4096};
    EXPECT_EQ(output_grad_x_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluGradTest, SituGluGrad_infershape_fp32_legal_input)
{
    ge::op::SituGluGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("x", create_desc({4, 8}, ge::DT_FLOAT));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_grad_x_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 8};
    EXPECT_EQ(output_grad_x_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluGradTest, SituGluGrad_infershape_bf16_legal_input)
{
    ge::op::SituGluGrad op;
    op.UpdateInputDesc("grad_y", create_desc({16, 3}, ge::DT_BF16));
    op.UpdateInputDesc("x", create_desc({16, 6}, ge::DT_BF16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_grad_x_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {16, 6};
    EXPECT_EQ(output_grad_x_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluGradTest, SituGluGrad_infershape_dynamic_input)
{
    ge::op::SituGluGrad op;
    op.UpdateInputDesc("grad_y", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_grad_x_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {-2};
    EXPECT_EQ(output_grad_x_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SituGluGradTest, SituGluGrad_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SituGluGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("SituGluGrad")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType grad_y_ref = ge::DT_FLOAT16;
        ge::DataType x_ref = ge::DT_FLOAT16;
        ge::DataType output_ref = ge::DT_FLOAT16;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(2)
                                  .NodeIoNum(2, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&grad_y_ref, &x_ref})
                                  .OutputDataTypes({&output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(1), x_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
    }
}
