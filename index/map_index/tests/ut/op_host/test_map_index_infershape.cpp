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
 * \file test_map_index_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"

class MapIndexInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MapIndexInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MapIndexInfershapeTest TearDown" << std::endl; }
};

TEST_F(MapIndexInfershapeTest, map_index_infershape_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {24};
    gert::Shape input_shape_2 = {3};
    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, &input_shape_2})
                      .OutputShapes({&output_shape_0})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_shape_0.GetDimNum(), 0);
}

TEST_F(MapIndexInfershapeTest, map_index_inferdatatype_test)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType inputDtype = ge::DT_INT32;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtype, &inputDtype, &inputDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_invalid_x_dim_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8, 4};
    gert::Shape input_shape_1 = {24};
    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .OutputShapes({&output_shape_0})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_not_multiple_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {25};
    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .OutputShapes({&output_shape_0})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
