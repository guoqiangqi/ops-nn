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

#include "../../../../op_host/op_tiling/arch31/conv2d_v2_host_utils.h"

namespace {
conv2d_v2_host::Geometry BaseGeometry()
{
    conv2d_v2_host::Geometry geometry;
    geometry.batch = 1U;
    geometry.inChannels = 64U;
    geometry.inputH = 32U;
    geometry.inputW = 32U;
    geometry.outChannels = 16U;
    geometry.kernelH = 3U;
    geometry.kernelW = 3U;
    geometry.strideH = 2U;
    geometry.strideW = 2U;
    geometry.dilationH = 1U;
    geometry.dilationW = 1U;
    geometry.padTop = 1U;
    geometry.padBottom = 1U;
    geometry.padLeft = 1U;
    geometry.padRight = 1U;
    geometry.groups = 1U;
    return geometry;
}
} // namespace

TEST(Conv2DV2Arch31Tiling, AlignedAndBiasKeys)
{
    using conv2d_v2_tiling::Conv2DV2TilingDataPod;
    static_assert(sizeof(Conv2DV2TilingDataPod) == 88U, "tiling ABI drift");
    auto geometry = BaseGeometry();
    Conv2DV2TilingDataPod plan{};
    ASSERT_TRUE(conv2d_v2_host::BuildPlan(geometry, plan));
    EXPECT_EQ(plan.version, 2U);
    EXPECT_EQ(plan.outputH, 16U);
    EXPECT_EQ(plan.outputW, 16U);
    EXPECT_EQ(conv2d_v2_host::SelectTilingKey(geometry, plan), 1U);

    geometry.hasBias = true;
    ASSERT_TRUE(conv2d_v2_host::BuildPlan(geometry, plan));
    EXPECT_EQ(conv2d_v2_host::SelectTilingKey(geometry, plan), 4U);
}

TEST(Conv2DV2Arch31Tiling, GroupedAndKSplitKeys)
{
    auto geometry = BaseGeometry();
    geometry.inChannels = 10U;
    geometry.outChannels = 14U;
    geometry.groups = 2U;
    conv2d_v2_tiling::Conv2DV2TilingDataPod plan{};
    ASSERT_TRUE(conv2d_v2_host::BuildPlan(geometry, plan));
    EXPECT_EQ(plan.profile, 2U);
    EXPECT_EQ(conv2d_v2_host::SelectTilingKey(geometry, plan), 6U);

    geometry.inChannels = 40U;
    geometry.outChannels = 24U;
    ASSERT_TRUE(conv2d_v2_host::BuildPlan(geometry, plan));
    EXPECT_EQ(plan.profile, conv2d_v2_host::kKSplitNchwProfile);
    EXPECT_EQ(conv2d_v2_host::SelectTilingKey(geometry, plan), 7U);
}

TEST(Conv2DV2Arch31Tiling, DynamicPatchProjectionKey)
{
    auto geometry = BaseGeometry();
    geometry.inChannels = 6U;
    geometry.inputH = 448U;
    geometry.inputW = 448U;
    geometry.outChannels = 1152U;
    geometry.kernelH = 16U;
    geometry.kernelW = 16U;
    geometry.strideH = 16U;
    geometry.strideW = 16U;
    geometry.padTop = 0U;
    geometry.padBottom = 0U;
    geometry.padLeft = 0U;
    geometry.padRight = 0U;
    geometry.hasBias = true;
    conv2d_v2_tiling::Conv2DV2TilingDataPod plan{};
    ASSERT_TRUE(conv2d_v2_host::BuildPlan(geometry, plan));
    EXPECT_EQ(plan.outputH, 28U);
    EXPECT_EQ(plan.outputW, 28U);
    EXPECT_EQ(plan.profile, conv2d_v2_host::kPatchProjectionNchwProfile);
    EXPECT_EQ(conv2d_v2_host::SelectTilingKey(geometry, plan), 8U);
}

TEST(Conv2DV2Arch31Tiling, UnsupportedGeometryFailsClosed)
{
    auto geometry = BaseGeometry();
    geometry.nhwc = true;
    geometry.kernelH = 5U;
    geometry.kernelW = 5U;
    conv2d_v2_tiling::Conv2DV2TilingDataPod plan{};
    EXPECT_FALSE(conv2d_v2_host::BuildPlan(geometry, plan));

    geometry = BaseGeometry();
    geometry.strideH = 0U;
    EXPECT_FALSE(conv2d_v2_host::BuildPlan(geometry, plan));
}
