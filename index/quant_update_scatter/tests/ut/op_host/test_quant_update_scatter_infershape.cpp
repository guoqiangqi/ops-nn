/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_update_scatter_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infer_datatype_context_faker.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

// 按 quant_update_scatter_def.cpp 的真实契约参数化：var 取其合法 dtype 集合，
// 其余各路固定取合法 dtype，断言输出恒等于第一个输入 var 的 dtype
class QuantUpdateScatterInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(QuantUpdateScatterInferDataTypeTest, quant_update_scatter_inferdatatype_test)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantUpdateScatter");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType varDtype = GetParam();
    ge::DataType indicesDtype = ge::DT_INT32;
    ge::DataType updatesDtype = ge::DT_BF16;
    ge::DataType quantScalesDtype = ge::DT_BF16;
    ge::DataType quantZeroPointsDtype = ge::DT_BF16;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(5, 1)
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, quantScalesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, quantZeroPointsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes(
                          {&varDtype, &indicesDtype, &updatesDtype, &quantScalesDtype, &quantZeroPointsDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), varDtype);
}

INSTANTIATE_TEST_SUITE_P(QuantUpdateScatterInferDataTypeSuite, QuantUpdateScatterInferDataTypeTest,
                         testing::Values(ge::DT_INT8, ge::DT_HIFLOAT8, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2));

// 全异 dtype 合法组合：验证输出取的是第一个输入 var，而非 indices/updates/scales/zero_points
class QuantUpdateScatterInferDataTypeMixTest : public testing::Test {};

TEST_F(QuantUpdateScatterInferDataTypeMixTest, quant_update_scatter_inferdatatype_first_input_test)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantUpdateScatter");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType varDtype = ge::DT_INT8;
    ge::DataType indicesDtype = ge::DT_INT64;
    ge::DataType updatesDtype = ge::DT_FLOAT16;
    ge::DataType quantScalesDtype = ge::DT_FLOAT;
    ge::DataType quantZeroPointsDtype = ge::DT_INT32;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(5, 1)
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes(
                          {&varDtype, &indicesDtype, &updatesDtype, &quantScalesDtype, &quantZeroPointsDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), varDtype);
}
