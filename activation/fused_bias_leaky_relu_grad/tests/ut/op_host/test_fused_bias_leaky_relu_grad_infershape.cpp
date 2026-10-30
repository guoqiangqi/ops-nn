/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_bias_leaky_relu_grad_infershape.cpp
 * \brief Host infer-shape regression tests.
 */

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"

namespace {
ge::graphStatus RunInferShape(gert::Shape& yGrad, gert::Shape& features, gert::Shape& output)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedBiasLeakyReluGrad");
    if (impl == nullptr || impl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&yGrad, &features})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto status = impl->infer_shape(context);
    const auto* inferred = context->GetOutputShape(0);
    if (inferred != nullptr)
        output = *inferred;
    return status;
}
} // namespace

TEST(FusedBiasLeakyReluGradInferShape, DynamicBroadcastDimensionUsesKnownExtent)
{
    gert::Shape yGrad = {2, -1, 8};
    gert::Shape features = {2, 3, 8};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 3U);
    EXPECT_EQ(output.GetDim(0), 2);
    EXPECT_EQ(output.GetDim(1), 3);
    EXPECT_EQ(output.GetDim(2), 8);
}

TEST(FusedBiasLeakyReluGradInferShape, FixedIncompatibleDimensionsStillFail)
{
    gert::Shape yGrad = {2, 4, 8};
    gert::Shape features = {2, 3, 8};
    gert::Shape output;

    EXPECT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_FAILED);
}

TEST(FusedBiasLeakyReluGradInferShape, UnknownRankPropagates)
{
    gert::Shape yGrad = {-2};
    gert::Shape features = {2, 3, 8};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 1U);
    EXPECT_EQ(output.GetDim(0), -2);
}

TEST(FusedBiasLeakyReluGradInferShape, DynamicDimensionOnSecondInputUsesKnownExtent)
{
    gert::Shape yGrad = {2, 3, 8};
    gert::Shape features = {2, -1, 8};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 3U);
    EXPECT_EQ(output.GetDim(0), 2);
    EXPECT_EQ(output.GetDim(1), 3);
    EXPECT_EQ(output.GetDim(2), 8);
}

TEST(FusedBiasLeakyReluGradInferShape, BothDynamicDimensionsPreserveUnknownExtent)
{
    gert::Shape yGrad = {2, -1, 8};
    gert::Shape features = {2, -1, 8};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 3U);
    EXPECT_EQ(output.GetDim(1), -1);
}

TEST(FusedBiasLeakyReluGradInferShape, DynamicDimensionWithSingletonPreservesUnknownExtent)
{
    gert::Shape yGrad = {-1};
    gert::Shape features = {1};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 1U);
    EXPECT_EQ(output.GetDim(0), -1);
}

TEST(FusedBiasLeakyReluGradInferShape, DynamicDimensionWithRankMismatchBroadcasts)
{
    gert::Shape yGrad = {-1};
    gert::Shape features = {2, 3};
    gert::Shape output;

    ASSERT_EQ(RunInferShape(yGrad, features, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 2U);
    EXPECT_EQ(output.GetDim(0), 2);
    EXPECT_EQ(output.GetDim(1), 3);
}
