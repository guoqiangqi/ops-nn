/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "infershape_test_util.h" // NOLINT
#include "ut_op_common.h"
#include "../../../op_graph/apply_adam_v2_proto.h"

class ApplyAdamV2 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyAdamV2 SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ApplyAdamV2 TearDown" << std::endl;
    }
};

TEST_F(ApplyAdamV2, ApplyAdamV2_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape lrShape = {{1}, {1}};
    gert::StorageShape beta1Shape = {{1}, {1}};
    gert::StorageShape beta2Shape = {{1}, {1}};
    gert::StorageShape epsilonShape = {{1}, {1}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape maxGradNormShape = {{1}, {1}};
    gert::StorageShape globalGradNormShape = {{1}, {1}};
    gert::StorageShape weightDecayShape = {{1}, {1}};
    gert::StorageShape stepSizeShape = {{1}, {1}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&varShape, &mShape, &vShape, &lrShape, &beta1Shape, &beta2Shape, &epsilonShape,
                           &gradShape, &maxGradNormShape, &globalGradNormShape, &weightDecayShape, &stepSizeShape})
                      .OutputShapes({&varShape, &mShape, &vShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ApplyAdamV2, ApplyAdamV2_infershape_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape mShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape vShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape lrShape = {{1}, {1}};
    gert::StorageShape beta1Shape = {{1}, {1}};
    gert::StorageShape beta2Shape = {{1}, {1}};
    gert::StorageShape epsilonShape = {{1}, {1}};
    gert::StorageShape gradShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape maxGradNormShape = {{1}, {1}};
    gert::StorageShape globalGradNormShape = {{1}, {1}};
    gert::StorageShape weightDecayShape = {{1}, {1}};
    gert::StorageShape stepSizeShape = {{1}, {1}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&varShape, &mShape, &vShape, &lrShape, &beta1Shape, &beta2Shape, &epsilonShape,
                           &gradShape, &maxGradNormShape, &globalGradNormShape, &weightDecayShape, &stepSizeShape})
                      .OutputShapes({&varShape, &mShape, &vShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
