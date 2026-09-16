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
#include <type_traits>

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
    EXPECT_EQ(offsetof(TilingData, weightCachePolicy), 108UL);
    EXPECT_TRUE((std::is_same_v<decltype(TilingData::weightCachePolicy), uint32_t>));
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, MissingL2ClearsBypassFlag)
{
    auto platform = MakePlatform();
    EXPECT_EQ(platform.l2Size, 0UL);
    Solver solver(2UL, true);
    TilingData data{};
    data.weightCachePolicy = 1U;
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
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
    EXPECT_NE(cacheable.weightCachePolicy, 1U);

    TilingData bypass{};
    --platform.l2Size;
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, bypass));
    EXPECT_EQ(bypass.weightCachePolicy, 1U);
    cacheable.weightCachePolicy = 0U;
    bypass.weightCachePolicy = 0U;
    EXPECT_EQ(std::memcmp(&cacheable, &bypass, sizeof(TilingData)), 0);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsWeightsThatFitL2Cacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = WEIGHT_WORKING_SET_BYTES;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);

    platform.l2Size = std::numeric_limits<uint64_t>::max();
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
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
    EXPECT_EQ(data.weightCachePolicy, 1U);

    ++platform.l2Size;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsNdAndBiasWeightsCacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = 1UL;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data));
    ASSERT_EQ(data.weightCachePolicy, 1U);

    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data, false));
    EXPECT_EQ(data.weightNz, 0U);
    EXPECT_EQ(data.weightCachePolicy, 0U);

    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, data, true, true));
    EXPECT_EQ(data.hasBias, 1U);
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsWeightsReusedAcrossMTilesCacheable)
{
    auto platform = MakePlatform();
    platform.l2Size = 1UL;
    Solver solver(2UL, true);
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{4096UL, SINGLE_M_SHAPE.n, SINGLE_M_SHAPE.k}, data));
    ASSERT_GT(data.cubeNumBlocksM, 1U);
    EXPECT_EQ(data.weightCachePolicy, 0U);

    // Tail splitting also creates M reuse even if the basic tile covers M.
    ASSERT_TRUE(Solve(solver, platform, Shape{256UL, 33UL * 256UL, 512UL}, data));
    ASSERT_EQ(data.cubeNumBlocksM, 1U);
    ASSERT_GT(data.mTailTile, 1U);
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ReusedSolverRestoresConfiguredBufferCount)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver reusedSolver;
    Solver freshSolver;
    TilingData first{}, reused{}, fresh{}, repeated{};
    // The first shape admits the four-buffer/full-scale candidate. The long-K
    // shape uses two buffers. A prior selection must not become configuration.
    const Shape fourBufferShape{1UL, 576UL, 6144UL};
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

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ExplicitBufferConfigurationIsRespected)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    for (uint64_t buffers : {2UL, 4UL}) {
        Solver solver(buffers);
        TilingData data{};
        ASSERT_TRUE(Solve(solver, platform, Shape{1UL, 576UL, 6144UL}, data));
        EXPECT_EQ(data.l1BufferNum, buffers);
        ASSERT_TRUE(Solve(solver, platform, Shape{64UL, 13248UL, 49856UL}, data));
        EXPECT_EQ(data.l1BufferNum, buffers);
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, DefaultSolverOwnsConservativeFallback)
{
    auto platform = MakePlatform();
    platform.l0cSize = 4UL * KIB;
    const Shape shape{1024UL, 1024UL, 8192UL};
    Solver automatic;
    TilingData data{};
    ASSERT_TRUE(Solve(automatic, platform, shape, data));
    EXPECT_LE(static_cast<uint64_t>(data.baseM) * data.baseN * sizeof(float), platform.l0cSize);
    EXPECT_EQ(data.l1BufferNum, 2U);

    Solver withoutFallback(0UL, false);
    std::string reason;
    EXPECT_FALSE(withoutFallback.Solve(platform, shape, 32UL, false, true, true, true, ge::DT_BF16, data, reason));
    EXPECT_FALSE(reason.empty());
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, LargeLogicalGridKeepsBoundedFallbackPath)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    const Shape shape{1UL << 24, 1UL << 24, 64UL};
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.m, shape.m);
    EXPECT_EQ(data.n, shape.n);
    EXPECT_EQ(data.k, shape.k);
    EXPECT_EQ(data.usedCoreNum, platform.aicNum);
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, JointCandidatesRespectPlatformResources)
{
    for (uint64_t cores : {8UL, 29UL, 32UL, 64UL}) {
        auto platform = MakePlatform();
        platform.aicNum = cores;
        platform.l2Size = 128UL * 1024UL * KIB;
        Solver solver;
        for (const Shape shape : {Shape{1UL, 36864UL, 7168UL}, Shape{257UL, 12545UL, 8192UL},
                                  Shape{1024UL, 7776UL, 2656UL}, Shape{511UL, 3137UL, 7224UL}}) {
            TilingData data{};
            ASSERT_TRUE(Solve(solver, platform, shape, data));
            EXPECT_EQ(data.baseM % 16U, 0U);
            EXPECT_EQ(data.baseN % 16U, 0U);
            EXPECT_EQ(data.tileShapeKL1 % data.baseK, 0U);
            EXPECT_EQ(data.tileShapeScaleKL1 % data.tileShapeKL1, 0U);
            EXPECT_GT(data.usedCoreNum, 0U);
            EXPECT_LE(data.usedCoreNum, cores);
            EXPECT_LE(2UL * data.baseM * data.baseK, platform.l0aSize);
            EXPECT_LE(2UL * data.baseN * data.baseK, platform.l0bSize);
            EXPECT_LE(sizeof(float) * data.baseM * data.baseN, platform.l0cSize);
            const uint64_t k = (static_cast<uint64_t>(data.tileShapeKL1) + 63UL) / 64UL * 64UL;
            const uint64_t scaleK = (static_cast<uint64_t>(data.tileShapeScaleKL1) + 63UL) / 64UL * 64UL;
            const uint64_t mn = static_cast<uint64_t>(data.baseM) + data.baseN;
            EXPECT_LE(data.l1BufferNum / 2UL * mn * k + mn * scaleK / 32UL, 256UL * KIB);
            const uint64_t nUb = (static_cast<uint64_t>(data.nBubSize) + 15UL) / 16UL * 16UL;
            const uint64_t kUb = (static_cast<uint64_t>(data.kBubSize) + 63UL) / 64UL * 64UL;
            EXPECT_LE((data.l1BufferNum / 2UL + data.l1BufferNum) * nUb * kUb, platform.ubSize);
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesCompleteStreamingReference)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{64UL, 36864UL, 7168UL}, data));
    // N240 worsens both maximum B conversion and maximum MAC work. Keep
    // the complete N256/four-buffer reference, including its scale window.
    EXPECT_EQ(data.baseM, 64U);
    EXPECT_EQ(data.baseN, 256U);
    EXPECT_EQ(data.baseK, 128U);
    EXPECT_EQ(data.tileShapeKL1, 256U);
    EXPECT_EQ(data.tileShapeScaleKL1, 7168U);
    EXPECT_EQ(data.l1BufferNum, 4U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesCompleteResidentReference)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{256UL, 12544UL, 8192UL}, data));
    // The low-MAC reference has four actual scheduler tasks per core.
    // Its KL512/scale5120 tuple must survive the model resource reduction.
    EXPECT_EQ(data.baseM, 256U);
    EXPECT_EQ(data.baseN, 128U);
    EXPECT_EQ(data.tileShapeKL1, 512U);
    EXPECT_EQ(data.tileShapeScaleKL1, 5120U);
    EXPECT_EQ(data.l1BufferNum, 2U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, BalancesResidentMTail)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    // SWAT can distribute the short final M tile over the whole window.
    // Check the actual merged tile, rather than its L0 reservation (baseM).
    ASSERT_TRUE(Solve(solver, platform, Shape{1025UL, 3072UL, 7296UL}, data));
    ASSERT_EQ(data.mBaseTailSplitCnt, data.cubeNumBlocksM);
    EXPECT_GT(data.mTailMain, 0U);
    EXPECT_LT(data.mTailMain, 256U);
    EXPECT_EQ(data.baseK, 128U);
    EXPECT_LE(2UL * data.baseM * data.baseK, platform.l0aSize);
    EXPECT_LE(2UL * data.baseN * data.baseK, platform.l0bSize);
    EXPECT_LE(sizeof(float) * data.baseM * data.baseN, platform.l0cSize);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ReferenceDoesNotShrinkInitialK)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{1024UL, 3136UL, 7224UL}, data));
    // Keep K128 to avoid extra MMAD/operand commands. KL256 leaves room for
    // all scales, removing repeated scale MTE2 loads at the same SWAT work.
    EXPECT_EQ(data.baseK, 128U);
    EXPECT_EQ(data.baseM, 256U);
    EXPECT_EQ(data.baseN, 192U);
    EXPECT_EQ(data.tileShapeKL1, 256U);
    EXPECT_GE(data.tileShapeScaleKL1, 7224U);
    EXPECT_EQ(data.tileShapeScaleKL1 % data.tileShapeKL1, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesSingleWaveL0Step)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    // Doubling N and halving K keeps MAC work unchanged but adds operand
    // commands. These short tasks cannot amortize that extra issue cost.
    const Shape shapes[] = {{1UL, 3064UL, 512UL}, {1UL, 4096UL, 4096UL}};
    for (const auto& shape : shapes) {
        Solver solver;
        TilingData data{};
        ASSERT_TRUE(Solve(solver, platform, shape, data));
        EXPECT_GE(data.baseK, 256U);
        EXPECT_LE(static_cast<uint64_t>(data.cubeNumBlocksM) * data.cubeNumBlocksN, platform.aicNum);
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, CachesKl1AlignedPrefixBetweenOneAndTwoL2)
{
    auto platform = MakePlatform();
    const Shape shape{1UL, 36864UL, 7168UL};
    const uint64_t packedBytes = shape.k * shape.n / 2UL;
    const uint64_t workingSetBytes = packedBytes + shape.k / 32UL * shape.n;
    Solver solver;
    TilingData data{};
    for (uint64_t l2Bytes : {workingSetBytes / 2UL, workingSetBytes - 1UL}) {
        platform.l2Size = l2Bytes;
        ASSERT_TRUE(Solve(solver, platform, shape, data));
        ASSERT_EQ(data.cubeNumBlocksM, 1U);
        ASSERT_EQ(data.mTailTile, 1U);
        ASSERT_GT(data.weightCachePolicy, 1U);
        EXPECT_LT(data.weightCachePolicy, data.k);
        EXPECT_EQ(data.weightCachePolicy % data.tileShapeKL1, 0U);
        EXPECT_EQ(data.weightCachePolicy % 32U, 0U);
        const uint64_t cachedBytes = static_cast<uint64_t>(data.weightCachePolicy) * shape.n / 2UL;
        EXPECT_LE(cachedBytes, l2Bytes / 2UL);
        EXPECT_GT(cachedBytes + static_cast<uint64_t>(data.tileShapeKL1) * shape.n / 2UL, l2Bytes / 2UL);
    }
    platform.l2Size = workingSetBytes / 2UL - 1UL;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.weightCachePolicy, 1U);
    platform.l2Size = workingSetBytes;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, RetainsNormalWhenNoWholeKl1FitsPrefixBudget)
{
    auto platform = MakePlatform();
    // W=544 B and L2=543 B: the half-L2 budget holds fewer than K64 rows.
    platform.l2Size = 543UL;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{1UL, 16UL, 64UL}, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PrefixPolicyClearsForNdBiasAndMissingL2)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    const Shape shape{1UL, 36864UL, 7168UL};
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    ASSERT_GT(data.weightCachePolicy, 1U);
    ASSERT_TRUE(Solve(solver, platform, shape, data, false));
    EXPECT_EQ(data.weightCachePolicy, 0U);
    ASSERT_TRUE(Solve(solver, platform, shape, data, true, true));
    EXPECT_EQ(data.weightCachePolicy, 0U);
    platform.l2Size = 0UL;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
}
} // namespace
