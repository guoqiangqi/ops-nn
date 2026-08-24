/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include "../../../op_host/arch35/sigmoid_focal_loss_tiling_arch35.h"

namespace {

constexpr uint64_t kUbSize = 192U * 1024U;

TEST(SigmoidFocalLossReviewRegression, GenericPowerTileUsesTilingApiFactorFormula)
{
    for (uint64_t dtypeBytes : {sizeof(uint16_t), sizeof(float)}) {
        for (uint32_t maxLiveNodeCount : {1U, 3U, 7U}) {
            for (uint32_t extraBuffer : {0U, 256U}) {
                const auto plan = optiling::ComputeElewiseUbPlan(kUbSize, dtypeBytes, maxLiveNodeCount, extraBuffer);
                const uint64_t fixedPerElement = 3U * dtypeBytes + sizeof(int32_t) + 4U * sizeof(float);
                const uint64_t powerPerElement = static_cast<uint64_t>(maxLiveNodeCount) * sizeof(float);
                const uint64_t alignment = 256U / dtypeBytes;
                const uint64_t expectedTile = ((kUbSize - extraBuffer) / (fixedPerElement + powerPerElement) /
                                               alignment) *
                                              alignment;
                const uint64_t expectedPowerBytes = powerPerElement * expectedTile + extraBuffer;

                EXPECT_EQ(plan.tile, expectedTile);
                EXPECT_EQ(plan.powerTmpBufferSize, expectedPowerBytes);
                EXPECT_LE(fixedPerElement * expectedTile + expectedPowerBytes, kUbSize);
            }
        }
    }
}

TEST(SigmoidFocalLossReviewRegression, MeanScaleIsInvRTotalForReviewedShapesAndNeighbors)
{
    constexpr std::array<int64_t, 5> reviewedShapes = {
        191045745, 304381311, 285795441, 1139719632, 338135788,
    };
    for (int64_t reviewed : reviewedShapes) {
        for (int64_t total : {reviewed - 1, reviewed, reviewed + 1}) {
            const float oracle = 1.0F / static_cast<float>(total);
            EXPECT_EQ(optiling::ComputeReductionScale(total, 2), oracle);
            EXPECT_EQ(optiling::ComputeReductionScale(total, 1), 0.0F);
        }
    }
}

} // namespace
