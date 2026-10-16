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
 * \file test_mlp_gather_elements_infershape.cpp
 * \brief MlpGatherElements infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpGatherElementsInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpGatherElementsInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpGatherElementsInferShape Test TearDown" << std::endl; }
};

// 输出 y 的形状与 index 一致
TEST_F(MlpGatherElementsInferShape, mlp_gather_elements_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherElements"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherElements")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape index = {{8, 5}, {8, 5}};
    gert::StorageShape y = {{8, 5}, {8, 5}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&x, &index})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("dim", static_cast<int64_t>(1))
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yShape = context->GetOutputShape(0);
    ASSERT_NE(yShape, nullptr);
    EXPECT_EQ(yShape->GetDimNum(), 2U);
    EXPECT_EQ(yShape->GetDim(0), 8);
    EXPECT_EQ(yShape->GetDim(1), 5);
}

// 输出 dtype 与 x 一致
TEST_F(MlpGatherElementsInferShape, mlp_gather_elements_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherElements"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpGatherElements")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType xDtype = ge::DT_BF16;
    ge::DataType indexDtype = ge::DT_INT32;
    ge::DataType yDtype = ge::DT_BF16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 1)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&xDtype, &indexDtype})
                             .OutputDataTypes({&yDtype})
                             .Attr("dim", static_cast<int64_t>(1))
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
