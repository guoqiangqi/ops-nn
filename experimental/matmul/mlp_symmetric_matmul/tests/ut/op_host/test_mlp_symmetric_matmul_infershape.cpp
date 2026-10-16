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
 * \file test_mlp_symmetric_matmul_infershape.cpp
 * \brief MlpSymmetricMatmul infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>

#include "exe_graph/runtime/storage_shape.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_context_faker.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"

using namespace ge;

class MlpSymmetricMatmulInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpSymmetricMatmulInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpSymmetricMatmulInferShape Test TearDown" << std::endl; }
};

// 2D 输入 [M, K]：输出 y = a @ a^T 形状为 [M, M]
TEST_F(MlpSymmetricMatmulInferShape, mlp_symmetric_matmul_infer_shape_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSymmetricMatmul"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSymmetricMatmul")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape a = {{16, 32}, {16, 32}};
    gert::StorageShape y = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&a})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yShape = context->GetOutputShape(0);
    ASSERT_NE(yShape, nullptr);
    EXPECT_EQ(yShape->GetDimNum(), 2U);
    EXPECT_EQ(yShape->GetDim(0), 16);
    EXPECT_EQ(yShape->GetDim(1), 16);
}

// 3D 输入 [B, M, K]：输出 y 形状为 [B, M, M]
TEST_F(MlpSymmetricMatmulInferShape, mlp_symmetric_matmul_infer_shape_3d)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSymmetricMatmul")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape a = {{2, 16, 32}, {2, 16, 32}};
    gert::StorageShape y = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&a})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yShape = context->GetOutputShape(0);
    ASSERT_NE(yShape, nullptr);
    EXPECT_EQ(yShape->GetDimNum(), 3U);
    EXPECT_EQ(yShape->GetDim(0), 2);
    EXPECT_EQ(yShape->GetDim(1), 16);
    EXPECT_EQ(yShape->GetDim(2), 16);
}

// 输出 dtype 与输入一致
TEST_F(MlpSymmetricMatmulInferShape, mlp_symmetric_matmul_infer_dtype_success)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSymmetricMatmul")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType aDtype = ge::DT_BF16;
    ge::DataType yDtype = ge::DT_BF16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(1, 1)
                             .IrInstanceNum({1}, {1})
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&aDtype})
                             .OutputDataTypes({&yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
