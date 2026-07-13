/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include <iostream>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"

using namespace std;
using namespace ge;

class SparseToDenseInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SparseToDenseInferShapeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SparseToDenseInferShapeTest TearDown" << std::endl; }
};

TEST_F(SparseToDenseInferShapeTest, infer_shape_2d_float)
{
    std::string opType("SparseToDense");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->infer_shape;

    gert::StorageShape indices_shape = {{2, 2}, {2, 2}};
    gert::StorageShape output_shape_shape = {{2}, {2}};
    gert::StorageShape values_shape = {{2}, {2}};
    gert::StorageShape default_value_shape = {{1}, {1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 1)
                      .InputShapes({&indices_shape, &output_shape_shape, &values_shape, &default_value_shape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), 3);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), 4);
}

TEST_F(SparseToDenseInferShapeTest, infer_shape_3d_int32)
{
    std::string opType("SparseToDense");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->infer_shape;

    gert::StorageShape indices_shape = {{2, 3}, {2, 3}};
    gert::StorageShape output_shape_shape = {{3}, {3}};
    gert::StorageShape values_shape = {{2}, {2}};
    gert::StorageShape default_value_shape = {{1}, {1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 1)
                      .InputShapes({&indices_shape, &output_shape_shape, &values_shape, &default_value_shape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), 2);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), 3);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(2), 4);
}