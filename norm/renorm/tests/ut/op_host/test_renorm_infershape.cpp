/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>

#include "kernel_run_context_facker.h"

class Renorm : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Renorm Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Renorm Proto Test TearDown" << std::endl; }
};

TEST_F(Renorm, renorm_infershape_basic)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("Renorm")->infer_shape; 
    ASSERT_NE(func, nullptr);

    gert::Shape x_shape = {2, 3, 4};
    gert::Shape y_shape;

    auto context_holder = gert::InferShapeContextFaker()
                                .SetOpType("Renorm")
                                .NodeIoNum(1, 1)
                                .IrInstanceNum({1}, {1})
                                .InputShapes({&x_shape})
                                .OutputShapes({&y_shape})
                                .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                .Attr("p", 2.0f)
                                .Attr("dim", int64_t(1))
                                .Attr("maxnorm", 1.0f)
                                .Build();

    auto ctx = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(func(ctx), ge::GRAPH_SUCCESS);                               

    const gert::Shape *out_shape = ctx->GetOutputShape(0);
    ASSERT_NE(out_shape, nullptr);
    ASSERT_EQ(out_shape->GetDimNum(), size_t(3));
    EXPECT_EQ(out_shape->GetDim(0), int64_t(2));
    EXPECT_EQ(out_shape->GetDim(1), int64_t(3));
    EXPECT_EQ(out_shape->GetDim(2), int64_t(4));
}

TEST_F(Renorm, renorm_inferdatatype_float16)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("Renorm")->infer_datatype; 
    ASSERT_NE(func, nullptr);

    ge::DataType in_dtype = ge::DT_FLOAT16;
    ge::DataType out_dtype = ge::DT_FLOAT16;

    auto context_holder = gert::InferDataTypeContextFaker()
                                .IrInputNum(1)
                                .NodeIoNum(1, 1)
                                .NodeInputTd(0, in_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&in_dtype})
                                .OutputDataTypes({&out_dtype})
                                .Build();

    auto ctx = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(0), in_dtype);
}

TEST_F(Renorm, renorm_inferdatatype_float)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("Renorm")->infer_datatype; 
    ASSERT_NE(func, nullptr);

    ge::DataType in_dtype = ge::DT_FLOAT;
    ge::DataType out_dtype = ge::DT_FLOAT;

    auto context_holder = gert::InferDataTypeContextFaker()
                                .IrInputNum(1)
                                .NodeIoNum(1, 1)
                                .NodeInputTd(0, in_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&in_dtype})
                                .OutputDataTypes({&out_dtype})
                                .Build();

    auto ctx = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(0), in_dtype);
}

TEST_F(Renorm, renorm_inferdatatype_bf16)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("Renorm")->infer_datatype; 
    ASSERT_NE(func, nullptr);

    ge::DataType in_dtype = ge::DT_BF16;
    ge::DataType out_dtype = ge::DT_BF16;

    auto context_holder = gert::InferDataTypeContextFaker()
                                .IrInputNum(1)
                                .NodeIoNum(1, 1)
                                .NodeInputTd(0, in_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .InputDataTypes({&in_dtype})
                                .OutputDataTypes({&out_dtype})
                                .Build();

    auto ctx = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(0), in_dtype);
}