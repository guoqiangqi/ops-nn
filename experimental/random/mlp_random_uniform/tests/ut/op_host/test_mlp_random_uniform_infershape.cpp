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
 * \file test_mlp_random_uniform_infershape.cpp
 * \brief MlpRandomUniform infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"

using namespace ge;

class MlpRandomUniformInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpRandomUniformInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpRandomUniformInferShape Test TearDown" << std::endl; }
};

// 原地输出 self 与输入 self 形状一致
TEST_F(MlpRandomUniformInferShape, mlp_random_uniform_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape self = {{8, 64}, {8, 64}};
    gert::StorageShape out = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&self})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* outShape = context->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    EXPECT_EQ(outShape->GetDimNum(), 2U);
    EXPECT_EQ(outShape->GetDim(0), 8);
    EXPECT_EQ(outShape->GetDim(1), 64);
}

// 输出 dtype 与输入 self 一致（fp32）
TEST_F(MlpRandomUniformInferShape, mlp_random_uniform_infer_dtype_fp32)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType selfDtype = ge::DT_FLOAT;
    ge::DataType outDtype = ge::DT_UNDEFINED;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(1, 1)
                             .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&selfDtype})
                             .OutputDataTypes({&outDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// 输出 dtype 与输入 self 一致（bf16）
TEST_F(MlpRandomUniformInferShape, mlp_random_uniform_infer_dtype_bf16)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpRandomUniform")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType selfDtype = ge::DT_BF16;
    ge::DataType outDtype = ge::DT_UNDEFINED;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(1, 1)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&selfDtype})
                             .OutputDataTypes({&outDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
