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
 * \file test_mlp_index_put_infershape.cpp
 * \brief MlpIndexPut infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpIndexPutInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpIndexPutInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpIndexPutInferShape Test TearDown" << std::endl; }
};

// value 为 2 维：output 第 0 维动态（-1），末维与 value 一致
TEST_F(MlpIndexPutInferShape, mlp_index_put_infer_shape_2d_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape value = {{8, 16}, {8, 16}};
    gert::StorageShape indices = {{8}, {8}};
    gert::StorageShape output = {{6, 16}, {6, 16}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&value, &indices})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    EXPECT_EQ(outputShape->GetDimNum(), 2U);
    EXPECT_EQ(outputShape->GetDim(0), -1);
    EXPECT_EQ(outputShape->GetDim(1), 16);
}

// value 为 1 维：output 为 1 维且第 0 维动态（-1）
TEST_F(MlpIndexPutInferShape, mlp_index_put_infer_shape_1d_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape value = {{8}, {8}};
    gert::StorageShape indices = {{8}, {8}};
    gert::StorageShape output = {{6}, {6}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&value, &indices})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    EXPECT_EQ(outputShape->GetDimNum(), 1U);
    EXPECT_EQ(outputShape->GetDim(0), -1);
}

// 输出 dtype 与 value 一致
TEST_F(MlpIndexPutInferShape, mlp_index_put_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpIndexPut")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType valueDtype = ge::DT_BF16;
    ge::DataType indicesDtype = ge::DT_INT64;
    ge::DataType outputDtype = ge::DT_BF16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 1)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&valueDtype, &indicesDtype})
                             .OutputDataTypes({&outputDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
