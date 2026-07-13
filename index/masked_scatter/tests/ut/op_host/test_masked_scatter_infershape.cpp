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
 * \file test_masked_scatter_infershape.cpp
 * \brief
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

class MaskedScatterInferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MaskedScatterInferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MaskedScatterInferShape TearDown" << std::endl;
    }
};

// Basic 2D case: x shape [4, 32], mask shape [4, 32], updates shape [4, 32] -> y shape [4, 32]
TEST_F(MaskedScatterInferShape, case_basic_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_shape;

    gert::StorageShape xShape = {{4, 32}, {4, 32}};
    gert::StorageShape maskShape = {{4, 32}, {4, 32}};
    gert::StorageShape updatesShape = {{4, 32}, {4, 32}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&xShape, &maskShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 2);
    EXPECT_EQ(yShape.GetDim(0), 4);
    EXPECT_EQ(yShape.GetDim(1), 32);
}

// 1D case: x shape [128], mask shape [128], updates shape [128] -> y shape [128]
TEST_F(MaskedScatterInferShape, case_1d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_shape;

    gert::StorageShape xShape = {{128}, {128}};
    gert::StorageShape maskShape = {{128}, {128}};
    gert::StorageShape updatesShape = {{128}, {128}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&xShape, &maskShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 1);
    EXPECT_EQ(yShape.GetDim(0), 128);
}

// 3D case: x shape [2, 3, 64], mask shape [2, 3, 64], updates shape [2, 3, 64] -> y shape [2, 3, 64]
TEST_F(MaskedScatterInferShape, case_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_shape;

    gert::StorageShape xShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape maskShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape updatesShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&xShape, &maskShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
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

// Dynamic shape: x shape [-1, 32], mask shape [-1, 32], updates shape [-1, 32] -> y shape [-1, 32]
TEST_F(MaskedScatterInferShape, case_dynamic_shape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_shape;

    gert::StorageShape xShape = {{-1, 32}, {-1, 32}};
    gert::StorageShape maskShape = {{-1, 32}, {-1, 32}};
    gert::StorageShape updatesShape = {{-1, 32}, {-1, 32}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&xShape, &maskShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
TEST_F(MaskedScatterInferShape, InferDtype_case_float)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_FLOAT;
        ge::DataType inputMaskRef = ge::DT_BOOL;
        ge::DataType inputUpdatesRef = ge::DT_FLOAT;
        ge::DataType outputYRef = ge::DT_FLOAT;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(3)
                                .NodeIoNum(3, 1)
                                .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputMaskRef, &inputUpdatesRef})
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
TEST_F(MaskedScatterInferShape, InferDtype_case_int64)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_INT64;
        ge::DataType inputMaskRef = ge::DT_BOOL;
        ge::DataType inputUpdatesRef = ge::DT_INT64;
        ge::DataType outputYRef = ge::DT_INT64;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(3)
                                .NodeIoNum(3, 1)
                                .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputMaskRef, &inputUpdatesRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}

// InferDtype: x is BF16, output should be BF16
TEST_F(MaskedScatterInferShape, InferDtype_case_bf16)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputXRef = ge::DT_BF16;
        ge::DataType inputMaskRef = ge::DT_BOOL;
        ge::DataType inputUpdatesRef = ge::DT_BF16;
        ge::DataType outputYRef = ge::DT_BF16;
        auto contextHolder = gert::InferDataTypeContextFaker()
                                .IrInputNum(3)
                                .NodeIoNum(3, 1)
                                .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&inputXRef, &inputMaskRef, &inputUpdatesRef})
                                .OutputDataTypes({&outputYRef})
                                .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetInputDataType(0), inputXRef);
        EXPECT_EQ(context->GetOutputDataType(0), outputYRef);
    }
}

// 4D case: x shape [2, 4, 8, 16], mask shape [2, 4, 8, 16], updates shape [2, 4, 8, 16] -> y shape [2, 4, 8, 16]
TEST_F(MaskedScatterInferShape, case_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MskedScatter")->infer_shape;

    gert::StorageShape xShape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    gert::StorageShape maskShape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    gert::StorageShape updatesShape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&xShape, &maskShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 4);
    EXPECT_EQ(yShape.GetDim(0), 2);
    EXPECT_EQ(yShape.GetDim(1), 4);
    EXPECT_EQ(yShape.GetDim(2), 8);
    EXPECT_EQ(yShape.GetDim(3), 16);
}