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
 * \file test_index_fill_infershape.cpp
 * \brief
 */

#include "ut_op_util.h"
#include "infershape_test_util.h"
#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../op_graph/index_fill_proto.h"
#include "ut_op_common.h"

class IndexFill : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "IndexFill SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "IndexFill TearDown" << std::endl;
    }
};

// Basic case: x shape [1000, 1000], indices shape [500], value shape [1], dim=0, output shape = x shape
TEST_F(IndexFill, IndexFill_infershape_case_basic)
{
    ge::op::IndexFill op;
    op.UpdateInputDesc("x", create_desc({1000, 1000}, ge::DT_FLOAT16));
    op.UpdateInputDesc("indices", create_desc({500}, ge::DT_INT32));
    op.UpdateInputDesc("val", create_desc({1}, ge::DT_FLOAT16));
    op.SetAttr("dim", 0);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {1000, 1000};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

// 1D x: x shape [100], indices shape [3], dim=0
TEST_F(IndexFill, IndexFill_infershape_case_1d)
{
    ge::op::IndexFill op;
    op.UpdateInputDesc("x", create_desc({100}, ge::DT_INT32));
    op.UpdateInputDesc("indices", create_desc({3}, ge::DT_INT64));
    op.UpdateInputDesc("val", create_desc({}, ge::DT_INT32));
    op.SetAttr("dim", 0);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {100};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

// 3D x: x shape [2, 3, 4], indices shape [2], dim=1
TEST_F(IndexFill, IndexFill_infershape_case_3d)
{
    ge::op::IndexFill op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({2}, ge::DT_INT32));
    op.UpdateInputDesc("val", create_desc({1}, ge::DT_FLOAT));
    op.SetAttr("dim", 1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {2, 3, 4};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

// Scalar indices: x shape [5, 5], indices shape [] (0D), dim=0
TEST_F(IndexFill, IndexFill_infershape_case_scalar_indices)
{
    ge::op::IndexFill op;
    op.UpdateInputDesc("x", create_desc({5, 5}, ge::DT_FLOAT16));
    op.UpdateInputDesc("indices", create_desc({}, ge::DT_INT32));
    op.UpdateInputDesc("val", create_desc({}, ge::DT_FLOAT16));
    op.SetAttr("dim", 0);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {5, 5};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

// Dynamic shape: x shape [-1, 1000], dim=1
TEST_F(IndexFill, IndexFill_infershape_case_dynamic_shape)
{
    ge::op::IndexFill op;
    op.UpdateInputDesc("x", create_desc({-1, 1000}, ge::DT_FLOAT16));
    op.UpdateInputDesc("indices", create_desc({10}, ge::DT_INT32));
    op.UpdateInputDesc("val", create_desc({1}, ge::DT_FLOAT16));
    op.SetAttr("dim", 1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {-1, 1000};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

// InferDtype: x is INT64, output should be INT64
TEST_F(IndexFill, IndexFill_InferDtype_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_INT64;
        ge::DataType input_indices_ref = ge::DT_INT32;
        ge::DataType input_val_ref = ge::DT_INT64;
        ge::DataType output_y_ref = ge::DT_INT64;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 1)
                                  .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs(
                                      {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .InputDataTypes({&input_x_ref, &input_indices_ref, &input_val_ref})
                                  .OutputDataTypes({&output_y_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_x_ref);
        EXPECT_EQ(context->GetInputDataType(1), input_indices_ref);
        EXPECT_EQ(context->GetInputDataType(2), input_val_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
    }
}

// InferDtype: x is FLOAT16, output should be FLOAT16
TEST_F(IndexFill, IndexFill_InferDtype_case_2)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_FLOAT16;
        ge::DataType input_indices_ref = ge::DT_INT64;
        ge::DataType input_val_ref = ge::DT_FLOAT16;
        ge::DataType output_y_ref = ge::DT_FLOAT16;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs(
                                      {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .InputDataTypes({&input_x_ref, &input_indices_ref, &input_val_ref})
                                  .OutputDataTypes({&output_y_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_x_ref);
        EXPECT_EQ(context->GetInputDataType(1), input_indices_ref);
        EXPECT_EQ(context->GetInputDataType(2), input_val_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
    }
}