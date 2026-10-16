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
 * \file test_mlp_matmul_base_infershape.cpp
 * \brief MlpMatmulBase infershape 与 dtype 推导 UT
 */
#include <gtest/gtest.h>
#include <iostream>

#include "exe_graph/runtime/storage_shape.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_context_faker.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"

using namespace ge;

namespace {

class MlpMatmulBaseInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpMatmulBaseInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpMatmulBaseInferShape Test TearDown" << std::endl; }
};

TEST_F(MlpMatmulBaseInferShape, mlp_matmul_base_infer_shape_nn)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulBase")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape a = {{16, 32}, {16, 32}};
    gert::StorageShape b = {{32, 64}, {32, 64}};
    gert::StorageShape y = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&a, &b})
                      .OutputShapes({&y})
                      .Attr("trans_a", false)
                      .Attr("trans_b", false)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yShape = context->GetOutputShape(0);
    ASSERT_NE(yShape, nullptr);
    EXPECT_EQ(yShape->GetDimNum(), 2U);
    EXPECT_EQ(yShape->GetDim(0), 16);
    EXPECT_EQ(yShape->GetDim(1), 64);
}

TEST_F(MlpMatmulBaseInferShape, mlp_matmul_base_infer_shape_trans)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulBase")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // trans_a: a=[K, M]=[32, 16]; trans_b: b=[N, K]=[64, 32]; y=[M, N]=[16, 64]
    gert::StorageShape a = {{32, 16}, {32, 16}};
    gert::StorageShape b = {{64, 32}, {64, 32}};
    gert::StorageShape y = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&a, &b})
                      .OutputShapes({&y})
                      .Attr("trans_a", true)
                      .Attr("trans_b", true)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yShape = context->GetOutputShape(0);
    ASSERT_NE(yShape, nullptr);
    EXPECT_EQ(yShape->GetDimNum(), 2U);
    EXPECT_EQ(yShape->GetDim(0), 16);
    EXPECT_EQ(yShape->GetDim(1), 64);
}

TEST_F(MlpMatmulBaseInferShape, mlp_matmul_base_infer_dtype)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulBase")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType aDtype = ge::DT_BF16;
    ge::DataType yDtype = ge::DT_BF16;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 1)
                             .IrInstanceNum({1, 1}, {1})
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&aDtype, &aDtype})
                             .OutputDataTypes({&yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

} // namespace
