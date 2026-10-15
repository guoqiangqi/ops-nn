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
 * \file test_fused_cross_entropy_loss_with_max_sum_graph_infer.cpp
 * \brief FusedCrossEntropyLossWithMaxSum InferDataType UT (op_graph)
 */
#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataType4FusedCrossEntropyLossWithMaxSum(gert::InferDataTypeContext* context);
}

namespace {
gert::ContextHolder<gert::InferDataTypeContext> BuildFceDtypeContext(ge::DataType vocabDtype, size_t inputNum)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("FusedCrossEntropyLossWithMaxSum").OpName("FusedCrossEntropyLossWithMaxSum");
    builder.IONum(inputNum, 2);
    for (size_t i = 0; i < inputNum; ++i) {
        ge::DataType dt = (i == 5UL) ? vocabDtype : ge::DT_FLOAT;
        builder.InputTensorDesc(i, dt, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    return builder.Build();
}
} // namespace

// vocab 为 fp16 时输出仍为 DT_FLOAT
TEST(FceGraphInfer, InferDataTypeVocabFp16OutputsFp32)
{
    auto holder = BuildFceDtypeContext(ge::DT_FLOAT16, 6);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4FusedCrossEntropyLossWithMaxSum(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// vocab 为 fp32 时输出为 DT_FLOAT
TEST(FceGraphInfer, InferDataTypeVocabFp32OutputsFp32)
{
    auto holder = BuildFceDtypeContext(ge::DT_FLOAT, 6);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4FusedCrossEntropyLossWithMaxSum(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// vocab 为 bf16 时输出仍为 DT_FLOAT
TEST(FceGraphInfer, InferDataTypeVocabBf16OutputsFp32)
{
    auto holder = BuildFceDtypeContext(ge::DT_BF16, 6);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4FusedCrossEntropyLossWithMaxSum(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// vocab 缺省（仅 3 必选输入）时输出为 DT_FLOAT
TEST(FceGraphInfer, InferDataTypeVocabAbsentOutputsFp32)
{
    auto holder = BuildFceDtypeContext(ge::DT_FLOAT16, 3);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4FusedCrossEntropyLossWithMaxSum(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

TEST(FceGraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataType4FusedCrossEntropyLossWithMaxSum(nullptr), ge::GRAPH_FAILED);
}
