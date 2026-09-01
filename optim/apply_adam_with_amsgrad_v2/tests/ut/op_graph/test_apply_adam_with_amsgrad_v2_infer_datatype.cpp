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

class ApplyAdamWithAmsgradV2InferDataTypeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyAdamWithAmsgradV2InferDataTypeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ApplyAdamWithAmsgradV2InferDataTypeTest TearDown" << std::endl; }
};

// var/m/v/vhat 为 ref 输出，分别跟随同名输入（取异型验证独立取源）
TEST_F(ApplyAdamWithAmsgradV2InferDataTypeTest, apply_adam_with_amsgrad_v2_infer_datatype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWithAmsgradV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWithAmsgradV2")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    auto contextHolder = gert::OpInferDataTypeContextBuilder()
                             .OpType("ApplyAdamWithAmsgradV2")
                             .OpName("ApplyAdamWithAmsgradV2")
                             .IONum(11, 4)
                             .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensorDesc(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputTensorDesc(2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputTensorDesc(3, ge::FORMAT_ND, ge::FORMAT_ND)
                             .Build();
    auto context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputDataType(0), ge::DT_FLOAT16);
    ASSERT_EQ(context->GetInputDataType(1), ge::DT_FLOAT);
    ASSERT_EQ(context->GetInputDataType(2), ge::DT_BF16);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_BF16);
    EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT16);
}
