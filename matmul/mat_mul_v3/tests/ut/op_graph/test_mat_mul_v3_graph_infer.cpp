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
 * \file test_mat_mul_v3_graph_infer.cpp
 * \brief MatMulV3 InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeMatMulV3(gert::InferDataTypeContext* context);
}

namespace {
constexpr size_t kRequiredInputNum = 2; // x1/x2
constexpr size_t kInputNum = 4;         // x1/x2/bias/offset_w
constexpr size_t kOutputNum = 1;

gert::ContextHolder<gert::InferDataTypeContext> BuildMatMulV3DtypeContext(ge::DataType x1Dtype, ge::DataType x2Dtype,
                                                                          bool withBias = false,
                                                                          ge::DataType biasDtype = ge::DT_UNDEFINED)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MatMulV3").OpName("MatMulV3");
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

TEST(MatMulV3GraphInfer, InferDataTypeFp16Default)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp32Default)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV3GraphInfer, InferDataTypeBf16Default)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_BF16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp16InFp32Out)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV3GraphInfer, InferDataTypeBf16InFp32Out)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_BF16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp32InFp32Out)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(MatMulV3GraphInfer, RejectFp16InBf16Out)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_BF16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_FAILED);
}

TEST(MatMulV3GraphInfer, RejectFp32InFp16Out)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_FAILED);
}

TEST(MatMulV3GraphInfer, RejectInt8Input)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_INT8, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_FAILED);
}

TEST(MatMulV3GraphInfer, RejectMixedFp16Bf16Input)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_FAILED);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp16InWithFp32Bias)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp16InWithFp16Bias)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV3GraphInfer, RejectBf16BiasWithFp16Input)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_FAILED);
}

TEST(MatMulV3GraphInfer, InferDataTypeFp16InFp32OutWithFp16Bias)
{
    auto holder = BuildMatMulV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// 输出槽未初始化(builder残留DT_MAX)时视同未声明y,y跟随x1,不因残留值推导失败
TEST(MatMulV3GraphInfer, InferDataTypeUninitializedOutputSlot)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MatMulV3").OpName("MatMulV3");
    builder.IONum(kRequiredInputNum, kOutputNum);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_MAX);
    ASSERT_EQ(ops::InferDataTypeMatMulV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(MatMulV3GraphInfer, RejectsNullContext) { EXPECT_EQ(ops::InferDataTypeMatMulV3(nullptr), ge::GRAPH_FAILED); }
