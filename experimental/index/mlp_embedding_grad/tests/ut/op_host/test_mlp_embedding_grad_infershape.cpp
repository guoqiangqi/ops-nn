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
 * \file test_mlp_embedding_grad_infershape.cpp
 * \brief MlpEmbeddingGrad infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpEmbeddingGradInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpEmbeddingGradInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpEmbeddingGradInferShape Test TearDown" << std::endl; }
};

// 输出 gradOut 形状为 [numWeights, gradIn.dim(1)]
TEST_F(MlpEmbeddingGradInferShape, mlp_embedding_grad_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpEmbeddingGrad"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpEmbeddingGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape sortedIndex = {{8}, {8}};
    gert::StorageShape indice = {{8}, {8}};
    gert::StorageShape gradIn = {{8, 16}, {8, 16}};
    gert::StorageShape gradOut = {{6, 16}, {6, 16}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&sortedIndex, &indice, &gradIn})
                      .OutputShapes({&gradOut})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("numWeights", static_cast<int64_t>(6))
                      .Attr("optZero", static_cast<int64_t>(1))
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* gradOutShape = context->GetOutputShape(0);
    ASSERT_NE(gradOutShape, nullptr);
    EXPECT_EQ(gradOutShape->GetDimNum(), 2U);
    EXPECT_EQ(gradOutShape->GetDim(0), 6);
    EXPECT_EQ(gradOutShape->GetDim(1), 16);
}

// 输出 dtype 与 gradIn 一致
TEST_F(MlpEmbeddingGradInferShape, mlp_embedding_grad_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpEmbeddingGrad"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpEmbeddingGrad")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType sortedIndexDtype = ge::DT_INT32;
    ge::DataType indiceDtype = ge::DT_INT32;
    ge::DataType gradInDtype = ge::DT_FLOAT16;
    ge::DataType gradOutDtype = ge::DT_FLOAT16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(3, 1)
                             .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&sortedIndexDtype, &indiceDtype, &gradInDtype})
                             .OutputDataTypes({&gradOutDtype})
                             .Attr("numWeights", static_cast<int64_t>(6))
                             .Attr("optZero", static_cast<int64_t>(1))
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
