/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"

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

void ExpectResourcesWithinCapacity(const Platform& platform, const TilingData& data);
void ExpectScaleWindowWithinCapacity(const Platform& platform, const TilingData& data);

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesTilingWireLayout)
{
    EXPECT_EQ(sizeof(TilingData), 120UL);
    EXPECT_EQ(alignof(TilingData), 8UL);
    EXPECT_EQ(offsetof(TilingData, weightCachePolicy), 108UL);
    EXPECT_EQ(offsetof(TilingData, ubBufferNum), 112UL);
    EXPECT_EQ(offsetof(TilingData, reserved), 116UL);
    EXPECT_TRUE((std::is_same_v<decltype(TilingData::weightCachePolicy), uint32_t>));
    EXPECT_TRUE((std::is_same_v<decltype(TilingData::ubBufferNum), uint32_t>));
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

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, AllowsNzBiasBypassAndKeepsNdCacheable)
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
    EXPECT_EQ(data.weightCachePolicy, 1U);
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

    // With only one N16 column, useful parallelism must reuse B across M.
    // Search can distribute it with basic blocks or compact M-tail splits.
    ASSERT_TRUE(Solve(solver, platform, Shape{256UL, 16UL, 512UL}, data));
    ASSERT_TRUE(data.cubeNumBlocksM > 1U || data.mTailTile > 1U);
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

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ForwardTileHandlesSmallL0CWithoutFallback)
{
    auto platform = MakePlatform();
    platform.l0cSize = 4UL * KIB;
    const Shape shape{1024UL, 1024UL, 8192UL};
    Solver automatic;
    TilingData data{}, direct{};
    ASSERT_TRUE(Solve(automatic, platform, shape, data));
    ExpectResourcesWithinCapacity(platform, data);

    // The resource-derived forward tile now fits this small L0C directly.
    // Disabling the fallback must not reject an otherwise feasible solution.
    Solver withoutFallback(0UL, false);
    std::string reason;
    ASSERT_TRUE(withoutFallback.Solve(platform, shape, 32UL, false, true, true, true, ge::DT_BF16, direct, reason));
    EXPECT_TRUE(reason.empty());
    EXPECT_EQ(std::memcmp(&data, &direct, sizeof(TilingData)), 0);

    // Even the minimum aligned 16x16 accumulator cannot fit below 1 KiB.
    platform.l0cSize = sizeof(float) * 16UL * 16UL - 1UL;
    EXPECT_FALSE(withoutFallback.Solve(platform, shape, 32UL, false, true, true, true, ge::DT_BF16, direct, reason));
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
            const uint64_t ubBuffers = data.ubBufferNum == 0U ? data.l1BufferNum : data.ubBufferNum;
            EXPECT_LE((ubBuffers / 2UL + ubBuffers) * nUb * kUb, platform.ubSize);
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ShortKRespectsPhysicalK64L0Capacity)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    for (uint64_t m : {1UL, 17UL}) {
        for (uint64_t k : {8UL, 16UL, 24UL, 32UL, 40UL, 48UL, 56UL, 64UL, 72UL, 88UL, 120UL}) {
            for (uint64_t n : {512UL, 520UL, 32768UL}) {
                SCOPED_TRACE(testing::Message() << "M=" << m << " K=" << k << " N=" << n);
                TilingData data{};
                ASSERT_TRUE(Solve(solver, platform, Shape{m, n, k}, data));
                // K24/N32768 previously passed a logical-K L0 check even
                // though the kernel loads K64 into each physical L0 slot.
                EXPECT_EQ(data.k, k);
                EXPECT_EQ(data.m, m);
                EXPECT_EQ(data.n, n);
                EXPECT_EQ(data.baseK % 64U, 0U);
                const uint64_t physicalK = (static_cast<uint64_t>(data.baseK) + 63UL) / 64UL * 64UL;
                const uint64_t physicalM = (static_cast<uint64_t>(data.baseM) + 15UL) / 16UL * 16UL;
                const uint64_t physicalN = (static_cast<uint64_t>(data.baseN) + 15UL) / 16UL * 16UL;
                EXPECT_LE(2UL * physicalM * physicalK, platform.l0aSize);
                EXPECT_LE(2UL * physicalN * physicalK, platform.l0bSize);
                ExpectResourcesWithinCapacity(platform, data);
            }
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PreservesMeasuredDtMainNetworkReference)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.hbmBytesPerCycle = 2560.0;
    platform.l2BytesPerCycle = 3200.0;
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

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ResidentCandidateRespectsResourceAndScaleWindowContracts)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    const Shape shape{256UL, 12544UL, 8192UL};
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    // The single-platform model no longer installs a separate reference
    // tuple. Preserve feasibility and the scale-window contract without
    // declaring an unmeasured EX08 geometry to be a performance golden.
    EXPECT_EQ(data.m, shape.m);
    EXPECT_EQ(data.n, shape.n);
    EXPECT_EQ(data.k, shape.k);
    EXPECT_EQ(data.weightCachePolicy, 0U);
    EXPECT_TRUE(data.l1BufferNum == 2U || data.l1BufferNum == 4U);
    EXPECT_TRUE(data.ubBufferNum == 2U || data.ubBufferNum == 4U);
    ExpectResourcesWithinCapacity(platform, data);
    ExpectScaleWindowWithinCapacity(platform, data);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ResidentMTailPreservesCoverageAndResources)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    // Ranking may choose a different logical grid. Validate the selected
    // tail partition, rather than requiring a particular measured geometry.
    constexpr uint64_t m = 1025UL;
    ASSERT_TRUE(Solve(solver, platform, Shape{m, 3072UL, 7296UL}, data));
    ASSERT_GE(data.mBaseTailSplitCnt, 1U);
    ASSERT_LE(data.mBaseTailSplitCnt, data.cubeNumBlocksM);
    const uint64_t normalCount = data.cubeNumBlocksM - data.mBaseTailSplitCnt;
    ASSERT_LT(normalCount * data.baseM, m);
    const uint64_t mergedM = m - normalCount * data.baseM;
    const uint64_t mainM = data.mBaseTailSplitCnt == 1U ? mergedM : data.mTailMain;
    ASSERT_GT(mainM, 0UL);
    ASSERT_LE(mainM, data.baseM);
    ASSERT_LT((data.mBaseTailSplitCnt - 1UL) * mainM, mergedM);
    const uint64_t lastM = mergedM - (data.mBaseTailSplitCnt - 1UL) * mainM;
    EXPECT_GT(lastM, 0UL);
    EXPECT_LE(lastM, mainM);
    EXPECT_EQ(normalCount * data.baseM + (data.mBaseTailSplitCnt - 1UL) * mainM + lastM, m);
    ExpectResourcesWithinCapacity(platform, data);
    ExpectScaleWindowWithinCapacity(platform, data);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, KeepsL0StepWithCapacityLimitedScaleWindow)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{1024UL, 3136UL, 7224UL}, data));
    // Keep K128 to avoid extra MMAD/operand commands. Independent ring depths
    // may spend more L1 on data, so the selected scale window need not cover
    // the full K. It must remain KL-aligned and fit within the available capacity.
    EXPECT_EQ(data.baseK, 128U);
    // Geometry and KL may now trade for a second L0C accumulator; the
    // K128 command and capacity contracts remain independent of that choice.
    ExpectResourcesWithinCapacity(platform, data);
    ExpectScaleWindowWithinCapacity(platform, data);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, SmallMSearchKeepsK128AndValidResources)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    // Preserve the K64 command guard while allowing K128 candidates with
    // better core balance than the earlier fixed K256 expectation.
    const Shape shapes[] = {{1UL, 3064UL, 512UL}, {1UL, 4096UL, 4096UL}};
    for (const auto& shape : shapes) {
        Solver solver;
        TilingData data{};
        ASSERT_TRUE(Solve(solver, platform, shape, data));
        EXPECT_GE(data.baseK, 128U);
        ExpectResourcesWithinCapacity(platform, data);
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
        // M1 retains headroom after A, both scales and the output; the
        // prefix may use more than half of L2 when these tensors are small.
        const uint64_t otherBytes = shape.k / 32UL * shape.n + shape.k + shape.k / 32UL + shape.n * 2UL;
        const uint64_t available = l2Bytes - otherBytes;
        const uint64_t budget = available - (available + 3UL) / 4UL;
        EXPECT_LE(cachedBytes, budget);
        EXPECT_GT(cachedBytes + static_cast<uint64_t>(data.tileShapeKL1) * shape.n / 2UL, budget);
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

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PrefixPolicySupportsBiasAndClearsForNdAndMissingL2)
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
    EXPECT_GT(data.weightCachePolicy, 1U);
    EXPECT_EQ(data.weightCachePolicy % data.tileShapeKL1, 0U);
    ExpectResourcesWithinCapacity(platform, data);
    platform.l2Size = 0UL;
    ASSERT_TRUE(Solve(solver, platform, shape, data));
    EXPECT_EQ(data.weightCachePolicy, 0U);
}

void ExpectResourcesWithinCapacity(const Platform& platform, const TilingData& data)
{
    ASSERT_GT(data.baseM, 0U);
    ASSERT_GT(data.baseN, 0U);
    ASSERT_GT(data.baseK, 0U);
    ASSERT_GT(data.tileShapeKL1, 0U);
    EXPECT_EQ(data.baseM % 16U, 0U);
    EXPECT_EQ(data.baseN % 16U, 0U);
    EXPECT_EQ(data.tileShapeKL1 % data.baseK, 0U);
    EXPECT_EQ(data.tileShapeScaleKL1 % data.tileShapeKL1, 0U);
    EXPECT_LE(2UL * data.baseM * data.baseK, platform.l0aSize);
    EXPECT_LE(2UL * data.baseN * data.baseK, platform.l0bSize);
    EXPECT_LE(sizeof(float) * data.baseM * data.baseN, platform.l0cSize);
    ASSERT_GE(platform.l1Size, 256UL * KIB);
    const uint64_t halfL1 = std::min(256UL * KIB, platform.l1Size - 256UL * KIB);
    const uint64_t mn = static_cast<uint64_t>(data.baseM) + data.baseN;
    const uint64_t kl = (static_cast<uint64_t>(data.tileShapeKL1) + 63UL) / 64UL * 64UL;
    const uint64_t sk = (static_cast<uint64_t>(data.tileShapeScaleKL1) + 63UL) / 64UL * 64UL;
    const uint64_t biasL1Bytes = data.hasBias ? (data.baseN * 2UL + 511UL) / 512UL * 512UL : 0UL;
    EXPECT_LE(data.l1BufferNum / 2UL * (mn * kl + biasL1Bytes) + mn * sk / 32UL, halfL1);
    const uint64_t n = (static_cast<uint64_t>(data.nBubSize) + 15UL) / 16UL * 16UL;
    const uint64_t k32 = (static_cast<uint64_t>(data.kBubSize) + 31UL) / 32UL * 32UL;
    const uint64_t k64 = (static_cast<uint64_t>(data.kBubSize) + 63UL) / 64UL * 64UL;
    const uint64_t ubBuffers = data.ubBufferNum == 0U ? data.l1BufferNum : data.ubBufferNum;
    const uint64_t biasUbBytes = data.hasBias ? 2UL * ubBuffers * ((data.baseN + 127UL) / 128UL * 256UL) : 0UL;
    // ND conversion reserves one extra output row; NZ uses padded K32 input.
    const uint64_t weightUbBytes = data.weightNz ? ubBuffers * n * (k32 / 2UL + k64) :
        ubBuffers * (data.nBubSize * k64 / 2UL + (n + 1UL) * k64);
    EXPECT_LE(weightUbBytes + biasUbBytes, platform.ubSize);
    EXPECT_GT(data.usedCoreNum, 0U);
    EXPECT_LE(data.usedCoreNum, platform.aicNum);
}

void ExpectScaleWindowWithinCapacity(const Platform& platform, const TilingData& data)
{
    ASSERT_GT(data.tileShapeKL1, 0U);
    ASSERT_GE(data.tileShapeScaleKL1, data.tileShapeKL1);
    EXPECT_EQ(data.tileShapeScaleKL1 % data.tileShapeKL1, 0U);
    // Search may choose a smaller scale window to reduce pipeline startup.
    // Require bounded allocation and complete K coverage, not maximal filling.
    const uint64_t maxWindow = (data.k + data.tileShapeKL1 - 1UL) / data.tileShapeKL1 * data.tileShapeKL1;
    EXPECT_LE(data.tileShapeScaleKL1, maxWindow);
    ExpectResourcesWithinCapacity(platform, data);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ExplicitL1UbCombinationsRespectSeparateCapacities)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    for (uint64_t l1Buffers : {2UL, 4UL}) {
        for (uint64_t ubBuffers : {2UL, 4UL}) {
            SCOPED_TRACE(testing::Message() << "L1=" << l1Buffers << " UB=" << ubBuffers);
            Solver reused(l1Buffers, true, ubBuffers);
            for (const Shape shape : {Shape{1UL, 36864UL, 7168UL}, Shape{64UL, 13248UL, 49856UL},
                                      Shape{129UL, 7976UL, 7056UL}}) {
                TilingData data{}, fresh{};
                ASSERT_TRUE(Solve(reused, platform, shape, data));
                EXPECT_EQ(data.l1BufferNum, l1Buffers);
                EXPECT_EQ(data.ubBufferNum, ubBuffers);
                ExpectResourcesWithinCapacity(platform, data);
                Solver single(l1Buffers, true, ubBuffers);
                ASSERT_TRUE(Solve(single, platform, shape, fresh));
                EXPECT_EQ(std::memcmp(&data, &fresh, sizeof(TilingData)), 0);
            }
        }
    }
}


TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, BiasSearchRespectsSeparateRingCapacities)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    // Include tiny tails, the newly balanced M269 case and long-K decode.
    for (const Shape shape : {Shape{7UL, 720UL, 816UL}, Shape{269UL, 31336UL, 24216UL},
                              Shape{208UL, 3048UL, 32504UL}, Shape{959UL, 26008UL, 480UL}}) {
        for (uint64_t l1 : {2UL, 4UL}) {
            for (uint64_t ub : {2UL, 4UL}) {
                Solver solver(l1, true, ub);
                TilingData data{};
                ASSERT_TRUE(Solve(solver, platform, shape, data, true, true));
                EXPECT_EQ(data.l1BufferNum, l1);
                EXPECT_EQ(data.ubBufferNum, ub);
                ExpectResourcesWithinCapacity(platform, data);
                ExpectScaleWindowWithinCapacity(platform, data);
            }
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, NdDecodeKeepsCoupledRingsAndConversionPaddingWithinCapacity)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.hbmBytesPerCycle = 2560.0F;
    platform.l2BytesPerCycle = 3200.0F;
    for (const Shape shape : {Shape{1UL, 32760UL, 30008UL}, Shape{126UL, 30160UL, 25448UL},
                              Shape{255UL, 16392UL, 32760UL}}) {
        for (const bool bias : {false, true}) {
            for (const uint64_t buffers : {0UL, 2UL, 4UL}) {
                Solver solver(buffers);
                TilingData data{};
                ASSERT_TRUE(Solve(solver, platform, shape, data, false, bias));
                EXPECT_EQ(data.weightNz, 0U);
                EXPECT_EQ(data.l1BufferNum, data.ubBufferNum);
                EXPECT_LE(data.tileShapeScaleKL1, 4UL * data.tileShapeKL1);
                EXPECT_EQ(data.kBubSize, std::min(shape.k, uint64_t{data.tileShapeKL1}));
                ExpectResourcesWithinCapacity(platform, data);
            }
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ShortKOutputTilesFitTwoL0CAccumulators)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.hbmBytesPerCycle = 2560.0;
    platform.l2BytesPerCycle = 3200.0;
    for (bool bias : {false, true}) {
        for (const Shape shape : {Shape{959UL, 26008UL, 480UL}, Shape{1021UL, 31312UL, 784UL}}) {
            Solver solver;
            TilingData data{};
            ASSERT_TRUE(Solve(solver, platform, shape, data, true, bias));
            EXPECT_LE(sizeof(float) * data.baseM * data.baseN, platform.l0cSize / 2UL);
            ExpectResourcesWithinCapacity(platform, data);
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ActualPlatformRatesKeepCycleNormalizationConsistent)
{
    struct Sku {
        uint64_t cores;
        uint64_t l2MiB;
        double frequencyGHz;
        double hbmRate;
    };
    // SDK9.2 PR_9589, DT_9591 and DT_9583; rates are whole-chip B/Cube-cycle.
    for (const Sku sku : {Sku{32UL, 128UL, 1.65, 992.0}, Sku{36UL, 128UL, 1.8, 2880.0},
                          Sku{32UL, 112UL, 1.65, 2240.0}}) {
        auto platform = MakePlatform();
        platform.aicNum = sku.cores;
        platform.l2Size = sku.l2MiB * 1024UL * KIB;
        platform.coreFreqGHz = sku.frequencyGHz;
        platform.vectorFreqGHz = sku.frequencyGHz;
        platform.hbmBytesPerCycle = sku.hbmRate;
        platform.l2BytesPerCycle = sku.cores * 100.0;
        platform.platformModelFallbackMask = 0U;
        for (const Shape shape : {Shape{16UL, 36864UL, 7168UL}, Shape{257UL, 12545UL, 8192UL}}) {
            Solver solver;
            TilingData original{}, scaled{};
            ASSERT_TRUE(Solve(solver, platform, shape, original));
            ExpectResourcesWithinCapacity(platform, original);
            auto sameCycleRates = platform;
            sameCycleRates.coreFreqGHz *= 2.0;
            sameCycleRates.vectorFreqGHz *= 2.0;
            // Scaling both clocks leaves their ratio and B/Cube-cycle fixed:
            // absolute time changes, but normalized candidate ordering must not.
            ASSERT_TRUE(Solve(solver, sameCycleRates, shape, scaled));
            EXPECT_EQ(std::memcmp(&original, &scaled, sizeof(TilingData)), 0);
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PartialCacheSingleRowUsesMeasuredStreamingGeometry)
{
    // Same kernel, different fabric rates. The PR regression came from
    // charging the cached prefix at HBM speed again in the UB credit bound.
    // These are measured ranking regressions, not resource-formula tests.
    for (const double hbmRate : {992.0, 2560.0}) {
        auto platform = MakePlatform();
        platform.l2Size = 128UL * 1024UL * KIB;
        platform.hbmBytesPerCycle = hbmRate;
        platform.l2BytesPerCycle = 3200.0;
        Solver solver;
        TilingData data{};
        ASSERT_TRUE(Solve(solver, platform, Shape{1UL, 36864UL, 7168UL}, data));
        EXPECT_EQ(data.baseN, 256U);
        EXPECT_EQ(data.baseK, 128U);
        EXPECT_EQ(data.tileShapeKL1, 256U);
        EXPECT_EQ(data.weightCachePolicy, 5120U);
        EXPECT_EQ(data.l1BufferNum, 4U);
        EXPECT_EQ(data.ubBufferNum, 4U);
        ExpectResourcesWithinCapacity(platform, data);
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PartialCacheCreditRetainsConservativeMultiRowDepth)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.hbmBytesPerCycle = 992.0;
    platform.l2BytesPerCycle = 3200.0;
    for (const bool bias : {false, true}) {
        Solver solver;
        TilingData data{};
        ASSERT_TRUE(Solve(solver, platform, Shape{52UL, 8544UL, 32864UL}, data, true, bias));
        // Averaging cached service on this path selected KL512 and regressed
        // PR device time. AIC backpressure needs a separate model first.
        EXPECT_EQ(data.baseM, 64U);
        EXPECT_EQ(data.baseN, 320U);
        EXPECT_EQ(data.tileShapeKL1, 256U);
        ExpectResourcesWithinCapacity(platform, data);
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, PartialCacheCreditRetainsBiasConsumerDepth)
{
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.hbmBytesPerCycle = 992.0;
    platform.l2BytesPerCycle = 3200.0;
    Solver solver;
    TilingData data{};
    ASSERT_TRUE(Solve(solver, platform, Shape{1UL, 24576UL, 11008UL}, data, true, true));
    // Extending the streaming credit to bias selected N384/KL128 and added
    // about 7 us on PR. Bias retains its existing consumer/producer bound.
    EXPECT_EQ(data.baseN, 256U);
    EXPECT_EQ(data.baseK, 128U);
    EXPECT_EQ(data.tileShapeKL1, 256U);
    ExpectResourcesWithinCapacity(platform, data);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ReusedSolverStartsAnIndependentSearchSession)
{
    // The helper is per Solve(), while the solver retains scratch storage.
    // Switch bottleneck, layout, bias and platform rates on one solver to
    // catch stale model/geometry/resource state crossing the new boundary.
    auto platform = MakePlatform();
    platform.l2Size = 128UL * 1024UL * KIB;
    platform.l2BytesPerCycle = 3200.0;
    Solver reused;
    for (const double hbmRate : {992.0, 2560.0, 992.0}) {
        platform.hbmBytesPerCycle = hbmRate;
        for (const Shape shape : {Shape{1UL, 36864UL, 7168UL}, Shape{257UL, 1000UL, 65288UL},
                                  Shape{7UL, 816UL, 720UL}}) {
            for (const bool weightNz : {true, false}) {
                for (const bool bias : {false, true}) {
                    Solver fresh;
                    TilingData expected{}, actual{};
                    ASSERT_TRUE(Solve(fresh, platform, shape, expected, weightNz, bias));
                    ASSERT_TRUE(Solve(reused, platform, shape, actual, weightNz, bias));
                    EXPECT_EQ(std::memcmp(&actual, &expected, sizeof(TilingData)), 0);
                }
            }
        }
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, MissingRatesMatchExplicitPrFallback)
{
    auto missing = MakePlatform();
    missing.l2Size = 128UL * 1024UL * KIB;
    missing.platformModelFallbackMask = 31U;
    auto explicitRates = missing;
    explicitRates.coreFreqGHz = 1.65;
    explicitRates.vectorFreqGHz = 1.65;
    explicitRates.hbmBytesPerCycle = missing.aicNum * 31.0;
    explicitRates.l2BytesPerCycle = missing.aicNum * 100.0;
    explicitRates.platformModelFallbackMask = 0U;
    for (const Shape shape : {Shape{1UL, 576UL, 6144UL}, Shape{64UL, 36864UL, 7168UL}}) {
        Solver solver;
        TilingData implicit{}, supplied{};
        ASSERT_TRUE(Solve(solver, missing, shape, implicit));
        ASSERT_TRUE(Solve(solver, explicitRates, shape, supplied));
        EXPECT_EQ(std::memcmp(&implicit, &supplied, sizeof(TilingData)), 0);
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, RejectsInvalidExplicitUbBufferCount)
{
    auto platform = MakePlatform();
    for (uint64_t buffers : {1UL, 3UL, 5UL}) {
        Solver solver(2UL, true, buffers);
        TilingData data{};
        std::string reason;
        EXPECT_FALSE(solver.Solve(platform, SINGLE_M_SHAPE, 32UL, false, true, true, true,
                                  ge::DT_BF16, data, reason));
        EXPECT_FALSE(reason.empty());
    }
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, InitializesEveryWireByte)
{
    auto platform = MakePlatform();
    Solver solver;
    TilingData clean{}, poisoned{};
    std::memset(&poisoned, 0xa5, sizeof(poisoned));
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, clean));
    ASSERT_TRUE(Solve(solver, platform, SINGLE_M_SHAPE, poisoned));
    EXPECT_EQ(poisoned.reserved, 0U);
    EXPECT_EQ(std::memcmp(&clean, &poisoned, sizeof(TilingData)), 0);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, ReadsWholeChipBytesPerCubeCycleFromPlatform)
{
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> cores{{"ai_core_cnt", "36"}};
    std::map<std::string, std::string> cube{{"cube_freq", "1800"}};
    std::map<std::string, std::string> vector{{"vec_freq", "1800"}};
    std::map<std::string, std::string> rates{{"ddr_rate", "80"}, {"l2_rate", "100"}};
    platform.SetPlatformRes("SoCInfo", cores);
    platform.SetPlatformRes("AICoreSpec", cube);
    platform.SetPlatformRes("VectorCoreSpec", vector);
    platform.SetPlatformRes("AICoreMemoryRates", rates);
    optiling::QuantBatchMatmulV4CompileInfo info{};
    info.aicNum = 36U;
    optiling::qbmmv4_platform::InitPlatformModel(&platform, info);
    EXPECT_DOUBLE_EQ(info.coreFreqGHz, 1.8);
    EXPECT_DOUBLE_EQ(info.vectorFreqGHz, 1.8);
    EXPECT_DOUBLE_EQ(info.hbmBytesPerCycle, 2880.0);
    EXPECT_DOUBLE_EQ(info.l2BytesPerCycle, 3600.0);
    EXPECT_EQ(info.platformModelFallbackMask, 0U);
}

TEST(QuantBatchMatmulV4WeightQuantMxSwatTiling, MarksInvalidPlatformFieldsAndRetainsValidRates)
{
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> cores{{"ai_core_cnt", "36.5"}};
    std::map<std::string, std::string> cube{{"cube_freq", "1800"}};
    std::map<std::string, std::string> vector{{"vec_freq", "nan"}};
    std::map<std::string, std::string> rates{{"ddr_rate", "-1"}, {"l2_rate", "99.5"}};
    platform.SetPlatformRes("SoCInfo", cores);
    platform.SetPlatformRes("AICoreSpec", cube);
    platform.SetPlatformRes("VectorCoreSpec", vector);
    platform.SetPlatformRes("AICoreMemoryRates", rates);
    optiling::QuantBatchMatmulV4CompileInfo info{};
    info.aicNum = 32U;
    optiling::qbmmv4_platform::InitPlatformModel(&platform, info);
    EXPECT_DOUBLE_EQ(info.coreFreqGHz, 1.8);
    EXPECT_DOUBLE_EQ(info.vectorFreqGHz, 1.8);
    EXPECT_DOUBLE_EQ(info.hbmBytesPerCycle, 992.0);
    EXPECT_DOUBLE_EQ(info.l2BytesPerCycle, 3184.0);
    EXPECT_EQ(info.platformModelFallbackMask, 1U | 4U | 8U);
}
} // namespace
