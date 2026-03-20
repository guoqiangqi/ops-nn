/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "infershape_test_util.h"

class ReluV3InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReluV3InfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ReluV3InfershapeTest TearDown" << std::endl;
    }
};

TEST_F(ReluV3InfershapeTest, test_case_static_shape_ok)
{
    ge::TensorDesc inputDesc = create_desc({2, 3, 4, 8}, ge::DT_FLOAT16);
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ReluV3")
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .InputShapes({&inputDesc.GetShape()})
                      .Build();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3")->infer_shape;
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeFunc, nullptr);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV3InfershapeTest, test_case_last_dim_not_align8_fail)
{
    ge::TensorDesc inputDesc = create_desc({2, 3, 4, 10}, ge::DT_FLOAT16);
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ReluV3")
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .InputShapes({&inputDesc.GetShape()})
                      .Build();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3")->infer_shape;
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeFunc, nullptr);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
