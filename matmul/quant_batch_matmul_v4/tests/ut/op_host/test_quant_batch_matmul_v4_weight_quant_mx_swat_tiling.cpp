/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"

namespace {
using Platform = optiling::WeightQuantMxSwatPlatformParam;
using Shape = optiling::WeightQuantMxSwatShapeParam;
using Solver = optiling::WeightQuantMxSwatTilingSolver;
using TilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData;

constexpr uint64_t KIB = 1024UL;
constexpr Shape SINGLE_M_SHAPE{1UL, 256UL, 512UL};
// Packed B is 64 KiB; one E8M0 byte per K32 group adds 4 KiB.
constexpr uint64_t WEIGHT_WORKING_SET_BYTES = 68UL * KIB;

Platform MakePlatform()
{
    // Omitted L2 preserves the existing six-field aggregate initialization.
    return {32UL, 248UL * KIB, 512UL * KIB, 64UL * KIB, 64UL * KIB, 256UL * KIB};
}

testing::AssertionResult Solve(Solver& solver, const Platform& platform, const Shape& shape, TilingData& data,
                               bool weightNz = true, bool hasBias = false)
{
    std::string reason;
    if (!solver.Solve(platform, shape, 32UL, hasBias, true, true, weightNz, ge::DT_BF16, data, reason)) {
        return testing::AssertionFailure() << reason;
    }
    return testing::AssertionSuccess();
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesTilingWireLayout)
{
    EXPECT_EQ(sizeof(TilingData), 112UL);
    EXPECT_EQ(alignof(TilingData), 8UL);
    EXPECT_EQ(offsetof(TilingData, disableWeightL2), 108UL);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, MissingL2ClearsBypassFlag)
{
    auto platform = MakePlatform();
    EXPECT_EQ(platform.l2Size, 0UL);
    Solver solver(2UL, true);
    TilingData data{};
    data.disableWeightL2 = 1U;
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.disableWeightL2, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, BypassesOnlyAboveTwiceL2)
{
    auto platform = MakePlatform();
    Solver solver(2UL, true);
    TilingData cacheable{};
    platform.l2Size = WEIGHT_WORKING_SET_BYTES / 2UL;
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, cacheable));
    ASSERT_EQ(cacheable.cubeNumBlocksM, 1U);
    ASSERT_EQ(cacheable.mTailTile, 1U);
    EXPECT_EQ(cacheable.disableWeightL2, 0U);

    TilingData bypass{};
    --platform.l2Size;
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, bypass));
    EXPECT_EQ(bypass.disableWeightL2, 1U);
    bypass.disableWeightL2 = 0U;
    EXPECT_EQ(std::memcmp(&cacheable, &bypass, sizeof(TilingData)), 0);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsNearCapacityWeightsCacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = WEIGHT_WORKING_SET_BYTES - 1UL;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.disableWeightL2, 0U);

    platform.l2Size = std::numeric_limits<uint64_t>::max();
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.disableWeightL2, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, CountsPhysicalWeightAndScalePadding)
{
    auto platform = MakePlatform();
    Solver solver(2UL, true);
    TilingData data{};
    const Shape shape{1UL, 24UL, 72UL};
    // NZ rounds K to 96 and N to 32: 1536 packed bytes. Scale B has four
    // K32 groups per column after K64 alignment: another 96 bytes.
    constexpr uint64_t WORKING_SET_BYTES = 1536UL + 96UL;
    platform.l2Size = WORKING_SET_BYTES / 2UL - 1UL;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.disableWeightL2, 1U);

    ++platform.l2Size;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.disableWeightL2, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsNdAndBiasWeightsCacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = 1UL;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    ASSERT_EQ(data.disableWeightL2, 1U);

    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data, false));
    EXPECT_EQ(data.weightNz, 0U);
    EXPECT_EQ(data.disableWeightL2, 0U);

    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data, true, true));
    EXPECT_EQ(data.hasBias, 1U);
    EXPECT_EQ(data.disableWeightL2, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsWeightsReusedAcrossMTilesCacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = 1UL;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{4096UL, SINGLE_M_SHAPE.n, SINGLE_M_SHAPE.k}, data));
    ASSERT_GT(data.cubeNumBlocksM, 1U);
    EXPECT_EQ(data.disableWeightL2, 0U);

    // Tail splitting also creates M reuse even if the basic tile covers M.
    ASSERT_TRUE(Solve(solver, platform, Shape{64UL, 33UL * 256UL, 512UL}, data));
    ASSERT_EQ(data.cubeNumBlocksM, 1U);
    ASSERT_GT(data.mTailTile, 1U);
    EXPECT_EQ(data.disableWeightL2, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ReusedSolverRestoresConfiguredBufferCount)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver reusedSolver(2UL, true);
    Solver freshSolver(2UL, true);
    TilingData first{}, reused{}, fresh{}, repeated{};
    // The first shape admits the four-buffer/full-scale candidate. The long-K
    // shape uses two buffers. A prior selection must not become configuration.
    const Shape fourBufferShape{1UL, 36864UL, 7168UL};
    const Shape twoBufferShape{64UL, 13248UL, 49856UL};
    ASSERT_TRUE(Solve(reusedSolver, platform, fourBufferShape, first));
    ASSERT_EQ(first.l1BufferNum, 4U);
    ASSERT_TRUE(Solve(reusedSolver, platform, twoBufferShape, reused));
    ASSERT_TRUE(Solve(freshSolver, platform, twoBufferShape, fresh));
    ASSERT_EQ(fresh.l1BufferNum, 2U);
    EXPECT_EQ(reused.l1BufferNum, 2U);
    EXPECT_EQ(std::memcmp(&reused, &fresh, sizeof(TilingData)), 0);

    ASSERT_TRUE(Solve(reusedSolver, platform, fourBufferShape, repeated));
    EXPECT_EQ(repeated.l1BufferNum, 4U);
    EXPECT_EQ(std::memcmp(&first, &repeated, sizeof(TilingData)), 0);
}
} // namespace
