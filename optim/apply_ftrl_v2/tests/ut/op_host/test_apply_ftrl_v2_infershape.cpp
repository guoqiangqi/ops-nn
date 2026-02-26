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
#include "../../../op_graph/apply_ftrl_v2_proto.h"

class ApplyFtrlV2 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyFtrlV2 SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ApplyFtrlV2 TearDown" << std::endl;
    }
};

TEST_F(ApplyFtrlV2, ApplyFtrlV2_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape accumShape = {{96, 256}, {96, 256}};
    gert::StorageShape linearShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape lrShape = {{1}, {1}};
    gert::StorageShape l1Shape = {{1}, {1}};
    gert::StorageShape l2Shape = {{1}, {1}};
    gert::StorageShape l2ShrinkageShape = {{1}, {1}};
    gert::StorageShape lrPowerShape = {{1}, {1}};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(9, 1)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&varShape, &accumShape, &linearShape, &gradShape,
                      &lrShape, &l1Shape, &l2Shape, &l2ShrinkageShape,
                      &lrPowerShape})
        .OutputShapes({&varShape})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ApplyFtrlV2, ApplyFtrlV2_infershape_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape accumShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape linearShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape gradShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape scalarShape = {{1}, {1}};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(9, 1)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&varShape, &accumShape, &linearShape, &gradShape,
                      &scalarShape, &scalarShape, &scalarShape, &scalarShape,
                      &scalarShape})
        .OutputShapes({&varShape})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ApplyFtrlV2, ApplyFtrlV2_infershape_case_2)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyFtrlV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{7, 2, 7, 8, 10}, {7, 2, 7, 8, 10}};
    gert::StorageShape accumShape = {{7, 2, 7, 8, 10}, {7, 2, 7, 8, 10}};
    gert::StorageShape linearShape = {{7, 2, 7, 8, 10}, {7, 2, 7, 8, 10}};
    gert::StorageShape gradShape = {{7, 2, 7, 8, 10}, {7, 2, 7, 8, 10}};
    gert::StorageShape scalarShape = {{1}, {1}};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(9, 1)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&varShape, &accumShape, &linearShape, &gradShape,
                      &scalarShape, &scalarShape, &scalarShape, &scalarShape,
                      &scalarShape})
        .OutputShapes({&varShape})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
