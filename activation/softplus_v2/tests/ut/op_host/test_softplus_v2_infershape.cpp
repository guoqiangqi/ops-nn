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
 * \file test_softplus_v2_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_faker.h"
#include "../../../op_graph/softplus_v2_proto.h"

class SoftplusV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SoftplusV2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SoftplusV2Infershape TearDown" << std::endl; }
};

TEST_F(SoftplusV2Infershape, infershape_1d)
{
    gert::StorageShape x_shape = {{1024}, {1024}};
    gert::StorageShape y_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .Build();

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftplusV2")->infer_shape;
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expectedOutputShape = {1024};
    EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), expectedOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_dynamic_dimension)
{
    gert::StorageShape xShape = {{-1, 4}, {-1, 4}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftplusV2")->infer_shape;
    ASSERT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expectedOutputShape = {-1, 4};
    EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), expectedOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_unknown_rank)
{
    gert::StorageShape xShape = {{-2}, {-2}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftplusV2")->infer_shape;
    ASSERT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expectedOutputShape = {-2};
    EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), expectedOutputShape);
}
