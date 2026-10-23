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
 * \file test_mat_mul_v2_graph_infer.cpp
 * \brief MatMulV2 InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeMatMulV2(gert::InferDataTypeContext* context);
}

namespace {
constexpr size_t kRequiredInputNum = 2; // x1/x2
constexpr size_t kInputNum = 3;         // x1/x2/bias
constexpr size_t kOutputNum = 1;

gert::ContextHolder<gert::InferDataTypeContext> BuildMatMulV2DtypeContext(ge::DataType x1Dtype, ge::DataType x2Dtype,
                                                                          bool withBias = false,
                                                                          ge::DataType biasDtype = ge::DT_UNDEFINED)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MatMulV2").OpName("MatMulV2");
    // 可选输入bias未实例化时,仅分配已实例化的输入槽,与真实图语义一致(未实例化的可选输入推导为DT_UNDEFINED)
    builder.IONum(withBias ? kInputNum : kRequiredInputNum, kOutputNum);
    builder.InputTensorDesc(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withBias) {
        builder.InputTensorDesc(2, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    // builder不提供输出dtype设置,输出槽残留DT_MAX;归一为DT_UNDEFINED模拟真实GE未声明输出的语义
    EXPECT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    return holder;
}
} // namespace

TEST(MatMulV2GraphInfer, InferDataTypeFp16OutFp16)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV2GraphInfer, InferDataTypeFp32OutFp32)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV2GraphInfer, InferDataTypeBf16OutBf16)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_BF16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

// 整数累加: int8/int4输入的y为int32
TEST(MatMulV2GraphInfer, InferDataTypeInt8InInt32Out)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_INT8, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST(MatMulV2GraphInfer, InferDataTypeInt4InInt32Out)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_INT4, ge::DT_INT4);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST(MatMulV2GraphInfer, InferDataTypeFp16InWithFp16Bias)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV2GraphInfer, InferDataTypeInt8InWithFp16Bias)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_INT8, ge::DT_INT8, true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

// 16进32出: float16输入显式声明float32输出
TEST(MatMulV2GraphInfer, InferDataTypeFp16InFp32Out)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV2GraphInfer, RejectMixedFp16Bf16Input)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_FAILED);
}

TEST(MatMulV2GraphInfer, RejectInt8InFp16Out)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_INT8, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_FAILED);
}

TEST(MatMulV2GraphInfer, RejectFp32InFp16Out)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_FAILED);
}

TEST(MatMulV2GraphInfer, RejectInt4BiasWithFp16Input)
{
    auto holder = BuildMatMulV2DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_INT4);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_FAILED);
}

// 输出槽未初始化(builder残留DT_MAX)时视同未声明y,y跟随baseOutDtype,不因残留值推导失败
TEST(MatMulV2GraphInfer, InferDataTypeUninitializedOutputSlot)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MatMulV2").OpName("MatMulV2");
    builder.IONum(kRequiredInputNum, kOutputNum);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_MAX);
    ASSERT_EQ(ops::InferDataTypeMatMulV2(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV2GraphInfer, RejectsNullContext) { EXPECT_EQ(ops::InferDataTypeMatMulV2(nullptr), ge::GRAPH_FAILED); }
