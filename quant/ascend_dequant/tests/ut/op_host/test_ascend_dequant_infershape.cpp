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
 * \file test_ascend_dequant_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"

class AscendDequantInferDataTypeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendDequantInferDataTypeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendDequantInferDataTypeTest TearDown" << std::endl; }
};

TEST_F(AscendDequantInferDataTypeTest, ascend_dequant_inferdatatype_default_test)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendDequant")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType xDtype = ge::DT_INT32;
    ge::DataType scaleDtype = ge::DT_UINT64;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&xDtype, &scaleDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(AscendDequantInferDataTypeTest, ascend_dequant_inferdatatype_with_attr_test)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendDequant")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType xDtype = ge::DT_INT32;
    ge::DataType scaleDtype = ge::DT_UINT64;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&xDtype, &scaleDtype})
                      .OutputDataTypes({&outputDtype})
                      .Attr("sqrt_mode", false)
                      .Attr("relu_flag", false)
                      .Attr("dtype", static_cast<int64_t>(ge::DT_FLOAT16))
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
