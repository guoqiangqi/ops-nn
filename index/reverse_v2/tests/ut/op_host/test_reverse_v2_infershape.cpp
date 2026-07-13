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
 * \file test_reverse_v2_infershape.cpp
 * \brief infershape UT for reverse_v2
 */

#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "ut_op_util.h"

using namespace std;

class ReverseV2InferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReverseV2InferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ReverseV2InferShape TearDown" << std::endl;
    }
};

// Basic 2D case: x shape [3, 5], axis [0, 1] -> y shape [3, 5]
TEST_F(ReverseV2InferShape, case_basic_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_shape;

    gert::StorageShape xShape = {{3, 5}, {3, 5}};
    gert::StorageShape axisShape = {{2}, {2}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&xShape, &axisShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 2);
    EXPECT_EQ(yShape.GetDim(0), 3);
    EXPECT_EQ(yShape.GetDim(1), 5);
}

// 1D case: x shape [128], axis [0] -> y shape [128]
TEST_F(ReverseV2InferShape, case_1d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_shape;

    gert::StorageShape xShape = {{128}, {128}};
    gert::StorageShape axisShape = {{1}, {1}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&xShape, &axisShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 1);
    EXPECT_EQ(yShape.GetDim(0), 128);
}

// 3D case: x shape [2, 3, 64], axis [0, 2] -> y shape [2, 3, 64]
TEST_F(ReverseV2InferShape, case_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_shape;

    gert::StorageShape xShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape axisShape = {{2}, {2}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&xShape, &axisShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 3);
    EXPECT_EQ(yShape.GetDim(0), 2);
    EXPECT_EQ(yShape.GetDim(1), 3);
    EXPECT_EQ(yShape.GetDim(2), 64);
}

// 4D case: x shape [1, 2, 3, 4], axis [0, 1, 2, 3] -> y shape [1, 2, 3, 4]
TEST_F(ReverseV2InferShape, case_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_shape;

    gert::StorageShape xShape = {{1, 2, 3, 4}, {1, 2, 3, 4}};
    gert::StorageShape axisShape = {{4}, {4}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&xShape, &axisShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 4);
    EXPECT_EQ(yShape.GetDim(0), 1);
    EXPECT_EQ(yShape.GetDim(1), 2);
    EXPECT_EQ(yShape.GetDim(2), 3);
    EXPECT_EQ(yShape.GetDim(3), 4);
}

// Dynamic shape: x shape [-1, 32], axis [1] -> y shape [-1, 32]
TEST_F(ReverseV2InferShape, case_dynamic_shape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_shape;

    gert::StorageShape xShape = {{-1, 32}, {-1, 32}};
    gert::StorageShape axisShape = {{1}, {1}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&xShape, &axisShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 2);
    EXPECT_EQ(yShape.GetDim(0), -1);
    EXPECT_EQ(yShape.GetDim(1), 32);
}

// InferDtype: x is FLOAT, output should be FLOAT
TEST_F(ReverseV2InferShape, InferDtype_case_float)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_FLOAT;
        ge::DataType inputAxisRef = ge::DT_INT64;
        ge::DataType outputYRef = ge::DT_FLOAT;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(2)
                                .NodeIoNum(2, 1)
                                .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputAxisRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}

// InferDtype: x is INT32, output should be INT32
TEST_F(ReverseV2InferShape, InferDtype_case_int32)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_INT32;
        ge::DataType inputAxisRef = ge::DT_INT32;
        ge::DataType outputYRef = ge::DT_INT32;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(2)
                                .NodeIoNum(2, 1)
                                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputAxisRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}

// InferDtype: x is FLOAT16, output should be FLOAT16
TEST_F(ReverseV2InferShape, InferDtype_case_float16)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_FLOAT16;
        ge::DataType inputAxisRef = ge::DT_INT64;
        ge::DataType outputYRef = ge::DT_FLOAT16;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(2)
                                .NodeIoNum(2, 1)
                                .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputAxisRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}

// InferDtype: x is INT64, output should be INT64
TEST_F(ReverseV2InferShape, InferDtype_case_int64)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_INT64;
        ge::DataType inputAxisRef = ge::DT_INT32;
        ge::DataType outputYRef = ge::DT_INT64;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(2)
                                .NodeIoNum(2, 1)
                                .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputAxisRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}