/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForActsUlq(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
constexpr uint32_t INPUT_NUM = 3;
constexpr uint32_t OUTPUT_NUM = 4;
constexpr uint32_t OUTPUT_Y_IDX = 0;
constexpr uint32_t OUTPUT_CLAMP_MIN_MASK_IDX = 1;
constexpr uint32_t OUTPUT_CLAMP_MAX_MASK_IDX = 2;
constexpr uint32_t OUTPUT_X_CLAMPED_LOSS_IDX = 3;

gert::ContextHolder<gert::InferDataTypeContext> BuildHolder(const ge::DataType cminDtype, const ge::DataType cmaxDtype,
                                                            const ge::DataType xDtype)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("ActsULQ").OpName("ActsULQ").IONum(INPUT_NUM, OUTPUT_NUM);
    builder.InputTensorDesc(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, cminDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, cmaxDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    for (uint32_t i = 0; i < OUTPUT_NUM; i++) {
        builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return builder.Build();
}
} // namespace

// default binding: all four outputs inherit the dtype of x
TEST(ActsUlqGraphInfer, InferDataTypeDefaultFollowsX)
{
    const ge::DataType xDtypes[] = {ge::DT_FLOAT16, ge::DT_FLOAT};
    for (auto xDtype : xDtypes) {
        auto holder = BuildHolder(xDtype, xDtype, xDtype);
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(ops::InferDataTypeForActsUlq(context), ge::GRAPH_SUCCESS);
        for (uint32_t i = 0; i < OUTPUT_NUM; i++) {
            EXPECT_EQ(context->GetOutputDataType(i), xDtype);
        }
    }
}

// predeclared bool masks are kept: y/x_clamped_loss follow x, both masks stay bool
TEST(ActsUlqGraphInfer, InferDataTypeKeepsPredeclaredBoolMask)
{
    const ge::DataType xDtypes[] = {ge::DT_FLOAT16, ge::DT_FLOAT};
    for (auto xDtype : xDtypes) {
        auto holder = BuildHolder(xDtype, xDtype, xDtype);
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(context->SetOutputDataType(OUTPUT_CLAMP_MIN_MASK_IDX, ge::DT_BOOL), ge::GRAPH_SUCCESS);
        ASSERT_EQ(context->SetOutputDataType(OUTPUT_CLAMP_MAX_MASK_IDX, ge::DT_BOOL), ge::GRAPH_SUCCESS);
        EXPECT_EQ(ops::InferDataTypeForActsUlq(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_Y_IDX), xDtype);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_CLAMP_MIN_MASK_IDX), ge::DT_BOOL);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_CLAMP_MAX_MASK_IDX), ge::DT_BOOL);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_X_CLAMPED_LOSS_IDX), xDtype);
    }
}

// predeclared mask dtype outside the legal set {x dtype, BOOL} is normalized back to the x dtype
TEST(ActsUlqGraphInfer, InferDataTypeNormalizesIllegalPredeclaredMask)
{
    const ge::DataType xDtypes[] = {ge::DT_FLOAT16, ge::DT_FLOAT};
    for (auto xDtype : xDtypes) {
        auto holder = BuildHolder(xDtype, xDtype, xDtype);
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(context->SetOutputDataType(OUTPUT_CLAMP_MIN_MASK_IDX, ge::DT_INT32), ge::GRAPH_SUCCESS);
        ASSERT_EQ(context->SetOutputDataType(OUTPUT_CLAMP_MAX_MASK_IDX, ge::DT_BF16), ge::GRAPH_SUCCESS);
        EXPECT_EQ(ops::InferDataTypeForActsUlq(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_CLAMP_MIN_MASK_IDX), xDtype);
        EXPECT_EQ(context->GetOutputDataType(OUTPUT_CLAMP_MAX_MASK_IDX), xDtype);
    }
}

// clamp dtype mismatch with x must be rejected
TEST(ActsUlqGraphInfer, InferDataTypeClampDtypeMismatchRejected)
{
    auto holder = BuildHolder(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForActsUlq(context), ge::GRAPH_FAILED);
}
