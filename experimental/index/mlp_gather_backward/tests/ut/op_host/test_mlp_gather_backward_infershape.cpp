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
 * \file test_mlp_gather_backward_infershape.cpp
 * \brief MlpGatherBackward infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpGatherBackwardInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpGatherBackwardInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpGatherBackwardInferShape Test TearDown" << std::endl; }
};

// 输出 gradx 形状为 [grady.dim(0)/topk, grady.dim(1)]
TEST_F(MlpGatherBackwardInferShape, mlp_gather_backward_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherBackward"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherBackward")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape grady = {{8, 16}, {8, 16}};
    gert::StorageShape idx = {{8}, {8}};
    gert::StorageShape gradx = {{4, 16}, {4, 16}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&grady, &idx})
                      .OutputShapes({&gradx})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("topk", static_cast<int64_t>(2))
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* gradxShape = context->GetOutputShape(0);
    ASSERT_NE(gradxShape, nullptr);
    EXPECT_EQ(gradxShape->GetDimNum(), 2U);
    EXPECT_EQ(gradxShape->GetDim(0), 4);
    EXPECT_EQ(gradxShape->GetDim(1), 16);
}

// 输出 dtype 与 grady 一致
TEST_F(MlpGatherBackwardInferShape, mlp_gather_backward_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherBackward"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherBackward")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType gradyDtype = ge::DT_FLOAT16;
    ge::DataType idxDtype = ge::DT_INT32;
    ge::DataType gradxDtype = ge::DT_FLOAT16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&gradyDtype, &idxDtype})
                             .OutputDataTypes({&gradxDtype})
                             .Attr("topk", static_cast<int64_t>(2))
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
