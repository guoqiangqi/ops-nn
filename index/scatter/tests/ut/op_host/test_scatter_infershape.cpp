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
 * \file test_scatter_infershape.cpp
 * \brief infershape UT for scatter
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

class ScatterInferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterInferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ScatterInferShape TearDown" << std::endl;
    }
};

// Basic 4D case: var [8, 4, 4096, 256], indices [8], updates [8, 4, 1, 256] -> y [8, 4, 4096, 256]
TEST_F(ScatterInferShape, case_basic_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter")->infer_shape;

    gert::StorageShape varShape = {{8, 4, 4096, 256}, {8, 4, 4096, 256}};
    gert::StorageShape indicesShape = {{8}, {8}};
    gert::StorageShape updatesShape = {{8, 4, 1, 256}, {8, 4, 1, 256}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&varShape, &indicesShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 4);
    EXPECT_EQ(yShape.GetDim(0), 8);
    EXPECT_EQ(yShape.GetDim(1), 4);
    EXPECT_EQ(yShape.GetDim(2), 4096);
    EXPECT_EQ(yShape.GetDim(3), 256);
}

// 2D case: var [3, 5], indices [3], updates [3, 1] -> y [3, 5]
TEST_F(ScatterInferShape, case_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter")->infer_shape;

    gert::StorageShape varShape = {{3, 5}, {3, 5}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 1}, {3, 1}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&varShape, &indicesShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 2);
    EXPECT_EQ(yShape.GetDim(0), 3);
    EXPECT_EQ(yShape.GetDim(1), 5);
}

// 3D case: var [2, 3, 64], indices [2], updates [2, 1, 64] -> y [2, 3, 64]
TEST_F(ScatterInferShape, case_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter")->infer_shape;

    gert::StorageShape varShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape indicesShape = {{2}, {2}};
    gert::StorageShape updatesShape = {{2, 1, 64}, {2, 1, 64}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&varShape, &indicesShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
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

// Output shape equals var shape even with BF16
TEST_F(ScatterInferShape, case_bf16)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Scatter")->infer_shape;

    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{2}, {2}};
    gert::StorageShape updatesShape = {{2, 8}, {2, 8}};
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&varShape, &indicesShape, &updatesShape})
                    .OutputShapes({&yShape})
                    .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yShape.GetDimNum(), 2);
    EXPECT_EQ(yShape.GetDim(0), 4);
    EXPECT_EQ(yShape.GetDim(1), 8);
}