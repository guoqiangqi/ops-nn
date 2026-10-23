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
#include "kernel_run_context_facker.h"

namespace {
void ExpectZeroCountShapeRangeIsRepresentable(const std::string& opType)
{
    gert::Shape valueMin{4};
    gert::Shape valueMax{4};
    gert::Shape indexMin{8};
    gert::Shape indexMax{8};
    gert::Shape countShape{1};
    gert::Range<gert::Shape> valueRange(&valueMin, &valueMax);
    gert::Range<gert::Shape> indexRange(&indexMin, &indexMax);
    gert::Range<gert::Shape> countRange(&countShape, &countShape);

    gert::Shape outValueMin{};
    gert::Shape outValueMax{};
    gert::Shape outIndexMin{2, 0};
    gert::Shape outIndexMax{2, 0};
    gert::Range<gert::Shape> outValueRange(&outValueMin, &outValueMax);
    gert::Range<gert::Shape> outIndexRange(&outIndexMin, &outIndexMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType(opType)
                      .IrInputNum(3)
                      .NodeIoNum(3, 2)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapeRanges({&valueRange, &indexRange, &countRange})
                      .OutputShapeRanges({&outValueRange, &outIndexRange})
                      .Build();

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeRange = opImpl->infer_shape_range;
    ASSERT_NE(inferShapeRange, nullptr);

    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeRange(context), ge::GRAPH_SUCCESS);

    const auto* valueMin = context->GetOutputShapeRange(0)->GetMin();
    const auto* valueMax = context->GetOutputShapeRange(0)->GetMax();
    const auto* indexMin = context->GetOutputShapeRange(1)->GetMin();
    const auto* indexMax = context->GetOutputShapeRange(1)->GetMax();
    ASSERT_EQ(valueMin->GetDimNum(), 1);
    ASSERT_EQ(valueMax->GetDimNum(), 1);
    ASSERT_EQ(indexMin->GetDimNum(), 2);
    ASSERT_EQ(indexMax->GetDimNum(), 2);
    EXPECT_EQ(valueMin->GetDim(0), 0);
    EXPECT_EQ(valueMax->GetDim(0), 4);
    EXPECT_LE(valueMin->GetDim(0), valueMax->GetDim(0));
    EXPECT_EQ(indexMin->GetDim(0), 2);
    EXPECT_EQ(indexMin->GetDim(1), 0);
    EXPECT_EQ(indexMax->GetDim(0), 2);
    EXPECT_EQ(indexMax->GetDim(1), 8);
    EXPECT_LE(indexMin->GetDim(0), indexMax->GetDim(0));
    EXPECT_LE(indexMin->GetDim(1), indexMax->GetDim(1));
}
} // namespace

TEST(NonZeroWithValueShapeInferShapeRange, IncludesZeroNonzeroCount)
{
    ExpectZeroCountShapeRangeIsRepresentable("NonZeroWithValueShape");
}

TEST(NonZeroWithValueShapeV2InferShapeRange, IncludesZeroNonzeroCount)
{
    ExpectZeroCountShapeRangeIsRepresentable("NonZeroWithValueShapeV2");
}
