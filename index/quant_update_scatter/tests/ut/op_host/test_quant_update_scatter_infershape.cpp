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
 * \file test_quant_update_scatter_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"

class QuantUpdateScatterInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(QuantUpdateScatterInferDataTypeTest, quant_update_scatter_inferdatatype_test)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantUpdateScatter")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType inputDtype = GetParam();
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(5, 1)
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtype, &inputDtype, &inputDtype, &inputDtype, &inputDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), inputDtype);
}

INSTANTIATE_TEST_SUITE_P(QuantUpdateScatterInferDataTypeSuite, QuantUpdateScatterInferDataTypeTest,
                         testing::Values(ge::DT_INT8, ge::DT_INT32, ge::DT_INT64, ge::DT_HIFLOAT8, ge::DT_FLOAT8_E4M3FN,
                                         ge::DT_FLOAT8_E5M2));
