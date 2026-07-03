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
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"

class BNTrainingReduceTiling : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "BNTrainingReduceTiling Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "BNTrainingReduceTiling Proto Test TearDown" << std::endl;
    }
};

TEST_F(BNTrainingReduceTiling, BNTrainingReduce_tiling_nchw_case_0)
{
    gert::StorageShape input_shape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->tiling;
    ge::graphStatus ret = tiling_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(BNTrainingReduceTiling, BNTrainingReduce_tiling_nhwc_case_0)
{
    gert::StorageShape input_shape = {{2, 4, 5, 3}, {2, 4, 5, 3}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->tiling;
    ge::graphStatus ret = tiling_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(BNTrainingReduceTiling, BNTrainingReduce_tiling_ncdhw_case_0)
{
    gert::StorageShape input_shape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->tiling;
    ge::graphStatus ret = tiling_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(BNTrainingReduceTiling, BNTrainingReduce_tiling_fp16_case_0)
{
    gert::StorageShape input_shape = {{4, 8, 16, 16}, {4, 8, 16, 16}};
    gert::StorageShape sum_shape = {{8}, {8}};
    gert::StorageShape square_sum_shape = {{8}, {8}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->tiling;
    ge::graphStatus ret = tiling_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}
