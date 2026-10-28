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
#include "../../../op_graph/sigmoid_cross_entropy_with_logits_proto.h"

class SigmoidCrossEntropyWithLogits : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SigmoidCrossEntropyWithLogits SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SigmoidCrossEntropyWithLogits TearDown" << std::endl; }
};

TEST_F(SigmoidCrossEntropyWithLogits, SigmoidCrossEntropyWithLogits_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape predictShape = {{96, 256}, {96, 256}};
    gert::StorageShape targetShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&predictShape, &targetShape})
                      .OutputShapes({&predictShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(SigmoidCrossEntropyWithLogits, SigmoidCrossEntropyWithLogits_infershape_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape predictShape = {{1024}, {1024}};
    gert::StorageShape targetShape = {{1024}, {1024}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&predictShape, &targetShape})
                      .OutputShapes({&predictShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// 4 维输入的 shape 传播：输出 loss 与 predict 保持同形状
TEST_F(SigmoidCrossEntropyWithLogits, SigmoidCrossEntropyWithLogits_infershape_case_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape predictShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape targetShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&predictShape, &targetShape})
                      .OutputShapes({&predictShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// UnknownRank（-2）输入的传播：InferShape4Elewise 将 UnknownRank 原样传播给输出 loss
TEST_F(SigmoidCrossEntropyWithLogits, SigmoidCrossEntropyWithLogits_infershape_unknown_rank)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidCrossEntropyWithLogits")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape predictShape = {{-2}, {-2}};
    gert::StorageShape targetShape = {{-2}, {-2}};
    gert::StorageShape lossShape = {{-2}, {-2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&predictShape, &targetShape})
                      .OutputShapes({&lossShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)->GetDim(0), -2);
}
