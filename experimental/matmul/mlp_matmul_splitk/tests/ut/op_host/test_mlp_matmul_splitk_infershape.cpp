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
 * \file test_mlp_matmul_splitk_infershape.cpp
 * \brief MlpMatmulSplitk infershape 与 dtype 推导 UT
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

class MlpMatmulSplitkInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpMatmulSplitkInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpMatmulSplitkInferShape Test TearDown" << std::endl; }
};

TEST_F(MlpMatmulSplitkInferShape, mlp_matmul_splitk_infer_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulSplitk")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape input = {{16, 32}, {16, 32}};
    gert::StorageShape weight = {{32, 64}, {32, 64}};
    gert::StorageShape output = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&input, &weight})
                      .OutputShapes({&output})
                      .Attr("isTransA", false)
                      .Attr("isTransB", false)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    EXPECT_EQ(outputShape->GetDimNum(), 2U);
    EXPECT_EQ(outputShape->GetDim(0), 16);
    EXPECT_EQ(outputShape->GetDim(1), 64);
}

TEST_F(MlpMatmulSplitkInferShape, mlp_matmul_splitk_infer_dtype)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulSplitk")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType dtype = ge::DT_FLOAT;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 1)
                             .IrInstanceNum({1, 1}, {1})
                             .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&dtype, &dtype})
                             .OutputDataTypes({&dtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

} // namespace
