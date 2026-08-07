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
#include "../../../op_graph/rms_norm_quant_v3_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class RmsNormQuantV3Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormQuantV3InferShapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormQuantV3InferShapeTest TearDown" << std::endl; }
};

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_shape_case1)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({64}, ge::DT_FLOAT));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    op.SetAttr("output_rstd", false);
    std::vector<int64_t> expected_y_shape = {8, 64};
    std::vector<int64_t> expected_rstd_shape = {};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_shape_case2)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({64}, ge::DT_FLOAT));

    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", 2);
    op.SetAttr("output_rstd", true);
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type", "output_rstd"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {8, 64};
    std::vector<int64_t> expected_rstd_shape = {8, 1};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_dtype_output_rstd_true)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3")->infer_datatype;
    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_INT8;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &y_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), y_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_dtype_output_rstd_false)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3")->infer_datatype;
    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_INT8;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &y_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), y_ref);
        // When output_rstd is false, rstd dtype should NOT be set
        EXPECT_NE(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_shape_m_not0_n_0_true)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({176, 0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({0}, ge::DT_FLOAT));

    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", 2);
    op.SetAttr("output_rstd", true);
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type", "output_rstd"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {176, 0};
    std::vector<int64_t> expected_rstd_shape = {176, 1};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_shape_m_0_n_not0_true)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({0, 100}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({100}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({100}, ge::DT_FLOAT));

    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", 2);
    op.SetAttr("output_rstd", true);
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type", "output_rstd"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {0, 100};
    std::vector<int64_t> expected_rstd_shape = {0, 1};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(RmsNormQuantV3Test, RmsNormQuantV3_infer_m_0_n_0_true)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({0, 0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({0}, ge::DT_FLOAT));

    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", 2);
    op.SetAttr("output_rstd", true);
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type", "output_rstd"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {0, 0};
    std::vector<int64_t> expected_rstd_shape = {0, 1};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

// ===================== CheckInputDtypeCombination error branches =====================

static ge::graphStatus RunInferDtypeV3(ge::DataType x, ge::DataType gamma, ge::DataType scales1, ge::DataType scales2,
                                       ge::DataType zp1, ge::DataType zp2, ge::DataType beta)
{
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3")->infer_datatype;
    if (data_type_func == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(7)
                              .NodeIoNum(7, 3)
                              .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(4, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(5, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(6, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                              .InputDataTypes({&x, &gamma, &scales1, &scales2, &zp1, &zp2, &beta})
                              .OutputDataTypes({&x, &x, &x})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    return data_type_func(context);
}

TEST_F(RmsNormQuantV3Test, InferDtype_x_gamma_mismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_scales1_invalid)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_scales2_invalid)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_scales1_scales2_mismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UNDEFINED,
                              ge::DT_UNDEFINED, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_zp1_zp2_mismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_beta_mismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_zp2_without_scales2)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_fp32_zp_wrong)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_fp16_scales1_fp16_zp_wrong)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_bf16_scales1_bf16_zp_wrong)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

// ===================== Happy path for uncovered branches =====================

TEST_F(RmsNormQuantV3Test, InferDtype_fp32_happy)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                              ge::DT_FLOAT),
              ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormQuantV3Test, InferDtype_bf16_scales1_fp32_happy)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormQuantV3Test, InferDtype_bf16_scales1_bf16_happy)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormQuantV3Test, InferDtype_fp16_scales1_fp16_zp_int8_happy)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8,
                              ge::DT_FLOAT16),
              ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormQuantV3Test, InferDtype_bf16_scales1_fp32_zp_int8_rejected)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferDtype_fp16_scales1_fp16_zp_fp32_rejected)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                              ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferShape_int4_odd_x_last_dim_rejected)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({4, 127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({127}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferShape_int4_odd_gamma_last_dim_rejected)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({128}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV3Test, InferShape_int4_odd_beta_last_dim_rejected)
{
    ge::op::RmsNormQuantV3 op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({128}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({127}, ge::DT_FLOAT16));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {1, 1, 1, 0, 0, 0, 1}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}
