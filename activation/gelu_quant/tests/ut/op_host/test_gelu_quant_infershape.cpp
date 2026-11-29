/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include <string>
#include <vector>
#include "infershape_test_util.h" // NOLINT      // NOLINT
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/gelu_quant_proto.h"

class GeluQuant : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GeluQuant SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GeluQuant TearDown" << std::endl; }
};

TEST_F(GeluQuant, GeluQuant_infershape_case_0)
{
    ge::op::GeluQuant op;
    op.UpdateInputDesc("x", create_desc({1, 128, 6912}, ge::DT_FLOAT16));
    op.UpdateInputDesc("input_scale", create_desc({6912}, ge::DT_FLOAT16));
    op.UpdateInputDesc("input_offset", create_desc({6912}, ge::DT_FLOAT16));

    op.SetAttr("approximate", "none");
    op.SetAttr("quant_mode", "dynamic");
    op.SetAttr("dst_type", 2);
    op.SetAttr("round_mode", "rint");

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    auto output_y = op.GetOutputDesc(0);
    auto output_scale = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {1, 128, 6912};
    std::vector<int64_t> expected_scale_shape = {1, 128};
    EXPECT_EQ(output_y.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(GeluQuant, GeluQuant_infershape_rank_validation)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluQuant");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    auto makeContext = [](gert::Shape* inputShape, const std::string& quantMode) {
        return gert::InferShapeContextFaker()
            .NodeIoNum(1, 2)
            .InputShapes(std::vector<gert::Shape*>{inputShape})
            .NodeAttrs({{"approximate", Ops::NN::AnyValue::CreateFrom<std::string>("none")},
                        {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>(quantMode)}})
            .Build();
    };

    gert::Shape scalarShape = {};
    auto scalarHolder = makeContext(&scalarShape, "dynamic");
    EXPECT_EQ(inferShapeFunc(scalarHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);

    auto nullInputHolder = makeContext(nullptr, "dynamic");
    EXPECT_EQ(inferShapeFunc(nullInputHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);

    gert::Shape rankOneShape = {16};
    auto rankOneDynamicHolder = makeContext(&rankOneShape, "dynamic");
    EXPECT_EQ(inferShapeFunc(rankOneDynamicHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);

    auto rankOneStaticHolder = makeContext(&rankOneShape, "static");
    auto rankOneStaticContext = rankOneStaticHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(rankOneStaticContext), ge::GRAPH_SUCCESS);
    ASSERT_NE(rankOneStaticContext->GetOutputShape(0), nullptr);
    ASSERT_NE(rankOneStaticContext->GetOutputShape(1), nullptr);
    EXPECT_EQ(rankOneStaticContext->GetOutputShape(0)->GetDimNum(), 1);
    EXPECT_EQ(rankOneStaticContext->GetOutputShape(0)->GetDim(0), 16);
    EXPECT_EQ(rankOneStaticContext->GetOutputShape(1)->GetDimNum(), 0);

    gert::Shape rankTwoShape = {16, 32};
    auto rankTwoDynamicHolder = makeContext(&rankTwoShape, "dynamic");
    auto rankTwoDynamicContext = rankTwoDynamicHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(rankTwoDynamicContext), ge::GRAPH_SUCCESS);
    ASSERT_NE(rankTwoDynamicContext->GetOutputShape(1), nullptr);
    EXPECT_EQ(rankTwoDynamicContext->GetOutputShape(1)->GetDimNum(), 1);
    EXPECT_EQ(rankTwoDynamicContext->GetOutputShape(1)->GetDim(0), 16);

    gert::Shape rankEightShape = {1, 1, 1, 1, 1, 1, 1, 1};
    auto rankEightHolder = makeContext(&rankEightShape, "dynamic");
    auto rankEightContext = rankEightHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(rankEightContext), ge::GRAPH_SUCCESS);
    ASSERT_NE(rankEightContext->GetOutputShape(0), nullptr);
    ASSERT_NE(rankEightContext->GetOutputShape(1), nullptr);
    EXPECT_EQ(rankEightContext->GetOutputShape(0)->GetDimNum(), 8);
    EXPECT_EQ(rankEightContext->GetOutputShape(1)->GetDimNum(), 7);
    for (size_t i = 0; i < 7; ++i) {
        EXPECT_EQ(rankEightContext->GetOutputShape(0)->GetDim(i), 1);
        EXPECT_EQ(rankEightContext->GetOutputShape(1)->GetDim(i), 1);
    }
    EXPECT_EQ(rankEightContext->GetOutputShape(0)->GetDim(7), 1);

    gert::Shape rankNineShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    auto rankNineHolder = makeContext(&rankNineShape, "dynamic");
    EXPECT_EQ(inferShapeFunc(rankNineHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);

    gert::Shape unknownRankShape = {-2};
    auto unknownRankHolder = makeContext(&unknownRankShape, "dynamic");
    auto unknownRankContext = unknownRankHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(unknownRankContext), ge::GRAPH_SUCCESS);
    ASSERT_NE(unknownRankContext->GetOutputShape(0), nullptr);
    ASSERT_NE(unknownRankContext->GetOutputShape(1), nullptr);
    ASSERT_EQ(unknownRankContext->GetOutputShape(0)->GetDimNum(), 1);
    EXPECT_EQ(unknownRankContext->GetOutputShape(0)->GetDim(0), -2);
    ASSERT_EQ(unknownRankContext->GetOutputShape(1)->GetDimNum(), 1);
    EXPECT_EQ(unknownRankContext->GetOutputShape(1)->GetDim(0), -2);
}

TEST_F(GeluQuant, GeluQuant_InferDtype_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GeluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_FLOAT16;
        ge::DataType input_scale_ref = ge::DT_FLOAT16;
        ge::DataType input_offset_ref = ge::DT_FLOAT16;
        ge::DataType output_y_ref = ge::DT_INT8;
        ge::DataType output_scale_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(4)
                                  .NodeIoNum(3, 2)
                                  .IrInstanceNum({1, 1, 1})
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"approximate", Ops::NN::AnyValue::CreateFrom<string>("none")},
                                              {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("dynamic")},
                                              {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                                              {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .InputDataTypes({&input_x_ref, &input_scale_ref, &input_offset_ref})
                                  .OutputDataTypes({&output_y_ref, &output_scale_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_x_ref);

        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), output_scale_ref);
    }
}

TEST_F(GeluQuant, GeluQuant_InferDtype_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GeluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_FLOAT16;
        ge::DataType input_scale_ref = ge::DT_FLOAT16;
        ge::DataType input_offset_ref = ge::DT_FLOAT16;
        ge::DataType output_y_ref = ge::DT_HIFLOAT8;
        ge::DataType output_scale_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(4)
                                  .NodeIoNum(3, 2)
                                  .IrInstanceNum({1, 1, 1})
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"approximate", Ops::NN::AnyValue::CreateFrom<string>("none")},
                                              {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("dynamic")},
                                              {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)},
                                              {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .InputDataTypes({&input_x_ref, &input_scale_ref, &input_offset_ref})
                                  .OutputDataTypes({&output_y_ref, &output_scale_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_x_ref);

        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), output_scale_ref);
    }
}
