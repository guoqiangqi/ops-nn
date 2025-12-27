/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_ctc_loss_v2_grad_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../../../tests/ut/common/any_value.h"
#include "../../../op_graph/ctc_loss_v2_grad_proto.h"

// ----------------CTCLossV2Grad-------------------
class CTCLossV2GradProtoTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "CTCLossV2Grad Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "CTCLossV2Grad Proto Test TearDown" << std::endl;
    }
};

TEST_F(CTCLossV2GradProtoTest, ctc_loss_v2_grad_infer_shape_test_1)
{
    int N = 32;
    int T = 944;
    int C = 29;
    int S = 285;

    ge::op::CTCLossV2Grad rnn_op;

    ge::Shape WShape({N, T, (2 * S + 8) / 8 * 8});
    ge::Shape XShape({T, N, C});
    ge::Shape YShape({N, S});
    ge::Shape ZShape({N});

    ge::TensorDesc grad_out_desc;
    grad_out_desc.SetDataType(ge::DT_FLOAT);
    grad_out_desc.SetShape(ZShape);
    grad_out_desc.SetOriginShape(ZShape);
    ge::TensorDesc log_probs_desc;
    log_probs_desc.SetDataType(ge::DT_FLOAT);
    log_probs_desc.SetShape(XShape);
    log_probs_desc.SetOriginShape(XShape);
    ge::TensorDesc targets_desc;
    targets_desc.SetDataType(ge::DT_INT32);
    targets_desc.SetShape(YShape);
    targets_desc.SetOriginShape(YShape);
    ge::TensorDesc input_lengths_desc;
    input_lengths_desc.SetDataType(ge::DT_INT32);
    input_lengths_desc.SetShape(ZShape);
    input_lengths_desc.SetOriginShape(ZShape);
    ge::TensorDesc target_lengths_desc;
    target_lengths_desc.SetDataType(ge::DT_INT32);
    target_lengths_desc.SetShape(ZShape);
    target_lengths_desc.SetOriginShape(ZShape);
    ge::TensorDesc neg_log_likelihood_desc;
    neg_log_likelihood_desc.SetDataType(ge::DT_FLOAT);
    neg_log_likelihood_desc.SetShape(ZShape);
    neg_log_likelihood_desc.SetOriginShape(ZShape);
    ge::TensorDesc log_alpha_desc;
    log_alpha_desc.SetDataType(ge::DT_FLOAT);
    log_alpha_desc.SetShape(WShape);
    log_alpha_desc.SetOriginShape(WShape);

    rnn_op.UpdateInputDesc("grad_out", grad_out_desc);
    rnn_op.UpdateInputDesc("log_probs", log_probs_desc);
    rnn_op.UpdateInputDesc("targets", targets_desc);
    rnn_op.UpdateInputDesc("input_lengths", input_lengths_desc);
    rnn_op.UpdateInputDesc("target_lengths", target_lengths_desc);
    rnn_op.UpdateInputDesc("neg_log_likelihood", neg_log_likelihood_desc);
    rnn_op.UpdateInputDesc("log_alpha", log_alpha_desc);

    // rt2.0
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(rnn_op, param), ge::GRAPH_SUCCESS);
    auto output_desc = rnn_op.GetOutputDesc("grad");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
    std::vector<int64_t> expected_output_shape = {T, N, C};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(CTCLossV2GradProtoTest, ctc_loss_v2_grad_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("CTCLossV2Grad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("CTCLossV2Grad")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType grad_out = ge::DT_FLOAT;
        ge::DataType log_probs = ge::DT_FLOAT;
        ge::DataType targets = ge::DT_INT64;
        ge::DataType input_lengths = ge::DT_INT64;
        ge::DataType target_lengths = ge::DT_INT64;
        ge::DataType neg_log_likelihood = ge::DT_FLOAT;
        ge::DataType log_alpha = ge::DT_FLOAT;
        ge::DataType grad = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .IrInputNum(6)
                .NodeIoNum(6, 2)
                .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeAttrs({
                    {"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")},
                    {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                })
                .InputDataTypes(
                    {&grad_out, &log_probs, &targets, &input_lengths, &target_lengths, &neg_log_likelihood, &log_alpha})
                .OutputDataTypes({&grad})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), grad_out);
        EXPECT_EQ(context->GetInputDataType(1), log_probs);
        EXPECT_EQ(context->GetInputDataType(2), targets);
        EXPECT_EQ(context->GetInputDataType(3), input_lengths);
        EXPECT_EQ(context->GetInputDataType(4), target_lengths);
        EXPECT_EQ(context->GetInputDataType(5), neg_log_likelihood);
        // EXPECT_EQ(context->GetInputDataType(6), log_alpha);
        EXPECT_EQ(context->GetOutputDataType(0), grad);
    }
}