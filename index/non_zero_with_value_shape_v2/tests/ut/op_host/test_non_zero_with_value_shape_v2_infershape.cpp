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
TEST(NonZeroWithValueShapeV2InferShapeRange, IncludesZeroNonzeroCount)
{
    gert::Shape valueInputMin{0};
    gert::Shape valueInputMax{4};
    gert::Shape indexInputMin{0};
    gert::Shape indexInputMax{8};
    // Shape ranges describe tensor shapes; the count tensor's runtime value is not available here.
    gert::Shape countShape{1};
    gert::Range<gert::Shape> valueRange(&valueInputMin, &valueInputMax);
    gert::Range<gert::Shape> indexRange(&indexInputMin, &indexInputMax);
    gert::Range<gert::Shape> countRange(&countShape, &countShape);

    gert::Shape outValueMin{};
    gert::Shape outValueMax{};
    gert::Shape outIndexMin{2, 0};
    gert::Shape outIndexMax{2, 0};
    gert::Range<gert::Shape> outValueRange(&outValueMin, &outValueMax);
    gert::Range<gert::Shape> outIndexRange(&outIndexMin, &outIndexMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType("NonZeroWithValueShapeV2")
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

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValueShapeV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape_range, nullptr);

    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_shape_range(context), ge::GRAPH_SUCCESS);

    const auto* valueMinOut = context->GetOutputShapeRange(0)->GetMin();
    const auto* valueMaxOut = context->GetOutputShapeRange(0)->GetMax();
    const auto* indexMinOut = context->GetOutputShapeRange(1)->GetMin();
    const auto* indexMaxOut = context->GetOutputShapeRange(1)->GetMax();
    ASSERT_EQ(valueMinOut->GetDimNum(), 1);
    ASSERT_EQ(valueMaxOut->GetDimNum(), 1);
    ASSERT_EQ(indexMinOut->GetDimNum(), 2);
    ASSERT_EQ(indexMaxOut->GetDimNum(), 2);
    EXPECT_EQ(valueMinOut->GetDim(0), 0);
    EXPECT_EQ(valueMaxOut->GetDim(0), 4);
    EXPECT_LE(valueMinOut->GetDim(0), valueMaxOut->GetDim(0));
    EXPECT_EQ(indexMinOut->GetDim(0), 2);
    EXPECT_EQ(indexMinOut->GetDim(1), 0);
    EXPECT_EQ(indexMaxOut->GetDim(0), 2);
    EXPECT_EQ(indexMaxOut->GetDim(1), 8);
    EXPECT_LE(indexMinOut->GetDim(0), indexMaxOut->GetDim(0));
    EXPECT_LE(indexMinOut->GetDim(1), indexMaxOut->GetDim(1));
}
} // namespace
