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
 * \file test_transpose_batch_mat_mul_graph_infer.cpp
 * \brief TransposeBatchMatMul InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForTransposeBatchMatMul(gert::InferDataTypeContext* context);
}

namespace {
constexpr size_t kRequiredInputNum = 2; // x1/x2
constexpr size_t kInputNum = 4;         // x1/x2/bias/scale

gert::ContextHolder<gert::InferDataTypeContext> BuildTransposeBatchMatMulDtypeContext(
    ge::DataType x1Dtype, ge::DataType x2Dtype, bool withScale = false, ge::DataType scaleDtype = ge::DT_INT64)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("TransposeBatchMatMul").OpName("TransposeBatchMatMul");
    // 可选输入scale未实例化时,仅分配已实例化的输入槽,与真实图语义一致(未实例化的可选输入推导为DT_UNDEFINED)
    builder.IONum(withScale ? kInputNum : kRequiredInputNum, 1);
    builder.InputTensorDesc(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withScale) {
        builder.InputTensorDesc(3, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    // builder不提供输出dtype设置,输出槽残留DT_MAX;归一为DT_UNDEFINED模拟真实GE未声明输出的语义
    EXPECT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    return holder;
}
} // namespace

TEST(TransposeBatchMatMulGraphInfer, InferDataTypeFp16OutFp16)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(TransposeBatchMatMulGraphInfer, InferDataTypeBf16OutBf16)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_BF16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

TEST(TransposeBatchMatMulGraphInfer, InferDataTypeFp32OutFp32)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(TransposeBatchMatMulGraphInfer, ScaleFp16InInt8Out)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_INT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST(TransposeBatchMatMulGraphInfer, ScaleBf16InInt8Out)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_BF16, ge::DT_BF16, true, ge::DT_INT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST(TransposeBatchMatMulGraphInfer, ScaleFp32InInt8Out)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT, ge::DT_FLOAT, true, ge::DT_UINT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST(TransposeBatchMatMulGraphInfer, RejectInt8Input)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_INT8, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_FAILED);
}

// def中x1/x2各组合始终成对同dtype,混合dtype在推导阶段即拒绝
TEST(TransposeBatchMatMulGraphInfer, RejectMixedFp16Bf16Input)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_FAILED);
}

// scale仅允许int64/uint64(def声明),其他dtype在推导阶段即拒绝
TEST(TransposeBatchMatMulGraphInfer, RejectFp32Scale)
{
    auto holder = BuildTransposeBatchMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForTransposeBatchMatMul(context), ge::GRAPH_FAILED);
}

TEST(TransposeBatchMatMulGraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataTypeForTransposeBatchMatMul(nullptr), ge::GRAPH_FAILED);
}
