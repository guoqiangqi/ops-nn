/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
gert::KernelRunContextHolder MakeContext(gert::Shape* x_shape, gert::Shape* segment_ids_shape,
                                         gert::Shape* num_segments_shape, gert::Shape* output_shape)
{
    return gert::InferShapeContextFaker()
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({x_shape, segment_ids_shape, num_segments_shape})
        .OutputShapes({output_shape})
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .Build();
}
} // namespace

TEST(UnsortedSegmentSumInferShape, ValidPrefixRankProducesExpectedOutput)
{
    auto infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentSum")->infer_shape;
    ASSERT_NE(infer_shape, nullptr);

    gert::Shape x_shape = {2, 3};
    gert::Shape segment_ids_shape = {2};
    gert::Shape num_segments_shape = {1};
    gert::Shape output_shape;
    auto holder = MakeContext(&x_shape, &segment_ids_shape, &num_segments_shape, &output_shape);

    ASSERT_EQ(infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    const auto* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2U);
    EXPECT_EQ(output->GetDim(0), -1);
    EXPECT_EQ(output->GetDim(1), 3);
}

TEST(UnsortedSegmentSumInferShape, EqualRankPrefixIsAccepted)
{
    auto infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentSum")->infer_shape;
    ASSERT_NE(infer_shape, nullptr);

    gert::Shape x_shape = {2, 3};
    gert::Shape segment_ids_shape = {2, 3};
    gert::Shape num_segments_shape = {1};
    gert::Shape output_shape;
    auto holder = MakeContext(&x_shape, &segment_ids_shape, &num_segments_shape, &output_shape);

    ASSERT_EQ(infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    const auto* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 1U);
    EXPECT_EQ(output->GetDim(0), -1);
}

TEST(UnsortedSegmentSumInferShape, SegmentIdsRankGreaterThanXRankMustFail)
{
    auto infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentSum")->infer_shape;
    ASSERT_NE(infer_shape, nullptr);

    gert::Shape x_shape = {4};
    gert::Shape segment_ids_shape = {4, 1};
    gert::Shape num_segments_shape = {1};
    gert::Shape output_shape;
    auto holder = MakeContext(&x_shape, &segment_ids_shape, &num_segments_shape, &output_shape);

    EXPECT_EQ(infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
