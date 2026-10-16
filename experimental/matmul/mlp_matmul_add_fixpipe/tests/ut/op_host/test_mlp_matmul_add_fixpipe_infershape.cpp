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
 * \file test_mlp_matmul_add_fixpipe_infershape.cpp
 * \brief MlpMatmulAddFixpipe infershape 与 dtype 推导 UT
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

class MlpMatmulAddFixpipeInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpMatmulAddFixpipeInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpMatmulAddFixpipeInferShape Test TearDown" << std::endl; }
};

TEST_F(MlpMatmulAddFixpipeInferShape, mlp_matmul_add_fixpipe_infer_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulAddFixpipe")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape a = {{16, 32}, {16, 32}};
    gert::StorageShape b = {{32, 64}, {32, 64}};
    gert::StorageShape c = {{16, 64}, {16, 64}};
    gert::StorageShape y = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&a, &b, &c})
                      .OutputShapes({&y})
                      .Attr("trans_a", false)
                      .Attr("trans_b", false)
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

TEST_F(MlpMatmulAddFixpipeInferShape, mlp_matmul_add_fixpipe_infer_dtype_from_c)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMatmulAddFixpipe")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType aDtype = ge::DT_BF16;
    ge::DataType cDtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({1, 1, 1}, {1})
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&aDtype, &aDtype, &cDtype})
                             .OutputDataTypes({&yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

} // namespace
