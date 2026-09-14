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
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/swiglu_group_quant_with_dual_axis_proto.h"

namespace {
const Runtime2TestParam kV2RuntimeParam{{"dst_type", "quant_mode", "block_size", "round_scale", "clamp_limit",
                                         "dst_type_max", "output_origin", "dim", "alpha", "bias", "interleaved"}};

void SetInput(ge::op::SwigluGroupQuantWithDualAxis& op, const char* name, const std::vector<int64_t>& dims, ge::DataType dtype)
{
    ge::TensorDesc desc;
    ge::Shape shape(dims);
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetOriginShape(shape);
    op.UpdateInputDesc(name, desc);
}

TEST(SwigluGroupQuantWithDualAxisInferShape, LastDimCanonicalizesToRowsByH)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {2, 6, 256}, ge::DT_FLOAT16);
    op.SetAttr("quant_mode", static_cast<int64_t>(5));

    ASSERT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({12, 128}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), std::vector<int64_t>({12, 2, 2}));
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), std::vector<int64_t>({12, 128}));
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), std::vector<int64_t>({1, 128, 2}));
    EXPECT_EQ(op.GetOutputDesc(4).GetShape().GetDims(), std::vector<int64_t>({0}));
}

TEST(SwigluGroupQuantWithDualAxisInferShape, OutputOriginUsesCanonicalRowsByH)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {2, 6, 256}, ge::DT_FLOAT16);
    op.SetAttr("output_origin", true);

    ASSERT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(4).GetShape().GetDims(), std::vector<int64_t>({12, 128}));
}

TEST(SwigluGroupQuantWithDualAxisInferShape, GroupedOutputsStillCoverAllRows)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {128, 66}, ge::DT_BF16);
    // InferShapeTest compacts disconnected optional descriptors. Connect the
    // preceding optional input so group_index keeps its production IR index 2.
    SetInput(op, "weight", {128}, ge::DT_FLOAT);
    SetInput(op, "group_index", {3}, ge::DT_INT64);

    ASSERT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({128, 33}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), std::vector<int64_t>({128, 1, 2}));
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), std::vector<int64_t>({128, 33}));
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), std::vector<int64_t>({5, 33, 2}));
}

TEST(SwigluGroupQuantWithDualAxisInferShape, NonGroupExactBlockDoesNotAddPaddingRow)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {128, 66}, ge::DT_FLOAT16);

    ASSERT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), std::vector<int64_t>({2, 33, 2}));
}

TEST(SwigluGroupQuantWithDualAxisInferShape, RejectsSingleAxisMode)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {65, 66}, ge::DT_FLOAT16);
    op.SetAttr("quant_mode", static_cast<int64_t>(1));

    EXPECT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_FAILED);
}

TEST(SwigluGroupQuantWithDualAxisInferShape, RejectsNonLastDim)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {4, 256}, ge::DT_FLOAT16);
    op.SetAttr("dim", static_cast<int64_t>(0));
    EXPECT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_FAILED);
}

TEST(SwigluGroupQuantWithDualAxisInferShape, RejectsInterleaved)
{
    ge::op::SwigluGroupQuantWithDualAxis op;
    SetInput(op, "x", {4, 256}, ge::DT_FLOAT16);
    op.SetAttr("interleaved", true);
    EXPECT_EQ(InferShapeTest(op, kV2RuntimeParam), ge::GRAPH_FAILED);
}
} // namespace
