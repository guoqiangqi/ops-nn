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
 * \file test_mlp_split_dim0_concat_infershape.cpp
 * \brief MlpSplitDim0Concat infershape 与 dtype 推导 UT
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

class MlpSplitDim0ConcatInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpSplitDim0ConcatInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpSplitDim0ConcatInferShape Test TearDown" << std::endl; }
};

// out = [dim0 / splitNum, dim1 * splitNum]
TEST_F(MlpSplitDim0ConcatInferShape, mlp_split_dim0_concat_infer_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSplitDim0Concat")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape input = {{8, 16}, {8, 16}};
    gert::StorageShape out = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&input})
                      .OutputShapes({&out})
                      .Attr("splitNum", static_cast<int64_t>(2))
                      .Attr("splitDim", static_cast<int64_t>(0))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* outShape = context->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    EXPECT_EQ(outShape->GetDimNum(), 2U);
    EXPECT_EQ(outShape->GetDim(0), 4);
    EXPECT_EQ(outShape->GetDim(1), 32);
}

// 输出 dtype 与输入一致
TEST_F(MlpSplitDim0ConcatInferShape, mlp_split_dim0_concat_infer_dtype)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpSplitDim0Concat")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType outDtype = ge::DT_FLOAT16;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(1, 1)
                             .IrInstanceNum({1}, {1})
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&inputDtype})
                             .OutputDataTypes({&outDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

} // namespace
