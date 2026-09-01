/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "op_impl_registry.h"
#include "op_infer_datatype_context_builder.h"

class ApplyAddSignInferDataTypeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyAddSignInferDataTypeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ApplyAddSignInferDataTypeTest TearDown" << std::endl; }
};

// var 为 ref 输出，跟随 var 输入（其余输入取异型做干扰）
TEST_F(ApplyAddSignInferDataTypeTest, apply_add_sign_infer_datatype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAddSign"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAddSign")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    auto contextHolder = gert::OpInferDataTypeContextBuilder()
                             .OpType("ApplyAddSign")
                             .OpName("ApplyAddSign")
                             .IONum(7, 1)
                             .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                             .Build();
    auto context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputDataType(0), ge::DT_FLOAT16);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
