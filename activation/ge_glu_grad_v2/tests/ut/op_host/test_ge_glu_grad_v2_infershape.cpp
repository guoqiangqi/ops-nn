/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 *
 * @file test_ge_glu_grad_v2_infershape.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "infer_datatype_context_faker.h"
#include "../../../op_graph/ge_glu_grad_v2_proto.h"

class GEGLUGRADV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GEGLUGRADV2 Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GEGLUGRADV2 Proto Test TearDown" << std::endl; }
};

TEST_F(GEGLUGRADV2, GEGLUGRADV2_infershape_diff_test_legal_input)
{
    ge::op::GeGluGradV2 op;
    op.UpdateInputDesc("dy", create_desc({4, 4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gelu", create_desc({4, 4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    op.SetAttr("approximate", 1);
    op.SetAttr("activate_left", false);
    Runtime2TestParam param{{"dim", "approximate", "activate_left"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_dx_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 4, 8};
    EXPECT_EQ(output_dx_desc.GetShape().GetDims(), expected_output_shape);
}

class GeGluGradV2InferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(GeGluGradV2InferDataTypeTest, ge_glu_grad_v2_inferdatatype_test)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GeGluGradV2");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType xDtype = GetParam();
    // dy 刻意取与 x 不同的合法 dtype，验证输出取的是输入 x 而非第一个输入 dy
    ge::DataType dyDtype = (xDtype == ge::DT_FLOAT16) ? ge::DT_BF16 : ge::DT_FLOAT16;
    ge::DataType geluDtype = xDtype;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .NodeInputTd(0, dyDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, geluDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&dyDtype, &xDtype, &geluDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), xDtype);
}

INSTANTIATE_TEST_SUITE_P(GeGluGradV2InferDataTypeSuite, GeGluGradV2InferDataTypeTest,
                         testing::Values(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT));
