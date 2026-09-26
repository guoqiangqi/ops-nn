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
 * \file test_scatter_add_bwd_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "../../../op_graph/scatter_add_bwd_proto.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"

class ScatterAddBwdProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterAddBwdProto Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterAddBwdProto Test TearDown" << std::endl; }
};

TEST_F(ScatterAddBwdProto, scatter_add_bwd_bf16_shape)
{
    ge::op::ScatterAddBwd op;
    op.UpdateInputDesc("y_grad", create_desc({8192, 1024}, ge::DT_BF16));
    op.UpdateInputDesc("x", create_desc({4096, 1024}, ge::DT_BF16));
    op.UpdateInputDesc("s", create_desc({4096}, ge::DT_BF16));
    op.UpdateInputDesc("indices", create_desc({4096}, ge::DT_INT32));

    std::vector<int64_t> expectedXGradShape = {4096, 1024};
    std::vector<int64_t> expectedSGradShape = {4096};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc("x_grad").GetShape().GetDims(), expectedXGradShape);
    EXPECT_EQ(op.GetOutputDesc("s_grad").GetShape().GetDims(), expectedSGradShape);
}

TEST_F(ScatterAddBwdProto, scatter_add_bwd_fp16_dtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterAddBwd"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterAddBwd")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType input = ge::DT_FLOAT16;
    ge::DataType indices = ge::DT_INT32;
    ge::DataType output = ge::DT_FLOAT16;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(4, 2)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&input, &input, &input, &indices})
                             .OutputDataTypes({&output, &output})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), output);
    EXPECT_EQ(context->GetOutputDataType(1), output);
}
