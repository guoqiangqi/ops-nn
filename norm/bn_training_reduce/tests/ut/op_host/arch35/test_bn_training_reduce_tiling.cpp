/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>

#include <gtest/gtest.h>

#include "../../../../op_host/arch35/bn_training_reduce_tiling_public.h"

namespace optiling {
namespace {

constexpr int64_t kTestUbSizeBytes = 256 * 1024;

BNTrainingReducePublicInputs MakeInputs(std::initializer_list<int64_t> shape, BNTrainingReducePublicFormat format)
{
    BNTrainingReducePublicInputs inputs;
    inputs.rank = static_cast<int32_t>(shape.size());
    size_t index = 0;
    for (const int64_t dim : shape) {
        inputs.shape[index++] = dim;
    }
    inputs.format = format;
    inputs.ubSize = kTestUbSizeBytes;
    const size_t channelIndex = format == BNTrainingReducePublicFormat::NHWC ? 3U : 1U;
    inputs.sumDim0 = inputs.shape[channelIndex];
    inputs.squareSumDim0 = inputs.shape[channelIndex];
    return inputs;
}

TEST(BNTrainingReduceTilingTest, DispatchesGroupPathByDeterministicMode)
{
    auto inputs = MakeInputs({32, 8, 64, 64}, BNTrainingReducePublicFormat::NCHW);
    inputs.systemWorkspaceSize = 4096;

    const auto nonDeterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(nonDeterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(nonDeterministicResult.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::GROUP_TAIL_R));
    EXPECT_EQ(nonDeterministicResult.workspaceSize, inputs.systemWorkspaceSize);

    inputs.deterministic = true;
    const auto deterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(deterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey,
              static_cast<int64_t>(BNTrainingReduceTilingKey::DETERMINISTIC_GROUP_TAIL_R));
    EXPECT_EQ(deterministicResult.blockDim, nonDeterministicResult.blockDim);
    EXPECT_EQ(deterministicResult.tilingData.tbe.blockRFactor, nonDeterministicResult.tilingData.tbe.blockRFactor);
    EXPECT_GT(deterministicResult.workspaceSize, nonDeterministicResult.workspaceSize);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwc)
{
    const auto inputs = MakeInputs({2, 4, 5, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwcEmptyChannel)
{
    const auto inputs = MakeInputs({2, 4, 5, 0}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(result.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::EMPTY));
    EXPECT_EQ(result.blockDim, 1U);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwcEmptyReduceAxis)
{
    const auto inputs = MakeInputs({0, 4, 5, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(result.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::EMPTY));
    EXPECT_EQ(result.tilingData.axisShape[0], 3);
    EXPECT_GT(result.tilingData.usedCoreNum, 0);
}

TEST(BNTrainingReduceTilingTest, SupportsNchwRank2)
{
    const auto inputs = MakeInputs({32, 8}, BNTrainingReducePublicFormat::NCHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, SupportsNcdhw)
{
    const auto inputs = MakeInputs({2, 3, 4, 5, 6}, BNTrainingReducePublicFormat::NCDHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, RejectsUnsupportedFormat)
{
    auto inputs = MakeInputs({2, 3, 4, 5}, BNTrainingReducePublicFormat::NCHW);
    inputs.format = static_cast<BNTrainingReducePublicFormat>(99);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, RejectsWrongRankForNhwc)
{
    const auto inputs = MakeInputs({2, 4, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, RejectsWrongRankForNcdhw)
{
    const auto inputs = MakeInputs({2, 3, 4, 5}, BNTrainingReducePublicFormat::NCDHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, SharedValidationRejectsInvalidSmallROutputs)
{
    auto inputs = MakeInputs({1, 64, 1, 3}, BNTrainingReducePublicFormat::NCHW);
    inputs.sumRank = 2;

    EXPECT_EQ(ValidateBNTrainingReducePublicInputs(inputs), BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

// Independent values captured from CANN 9.3.0 AutoTiling for the canndev
// unknown-shape tuple-reduce schedule on Ascend950DT_9592 (36 cores, 253952 B UB).
TEST(BNTrainingReduceTilingTest, MatchesTbeDynamicTupleReduce950)
{
    struct Reference {
        int32_t rank;
        int64_t shape[3];
        BNTrainingReducePublicDType dtype;
        int64_t key, blockA, blockR, ub;
        uint32_t blocks;
    };
    const Reference references[] = {
        {2, {8, 3, 1}, BNTrainingReducePublicDType::FLOAT32, 60010, 3, 3, 8, 1},
        {2, {32, 8, 1}, BNTrainingReducePublicDType::FLOAT32, 60010, 8, 8, 32, 1},
        {2, {10000, 3, 1}, BNTrainingReducePublicDType::FLOAT32, 60200, 1, 1, 1574, 7},
        {2, {3807672, 63, 1}, BNTrainingReducePublicDType::FLOAT32, 60100, 105769, 105769, 246, 36},
        {2, {3465129, 8, 1}, BNTrainingReducePublicDType::FLOAT32, 60100, 96254, 96254, 1968, 36},
        {2, {3, 1024, 1}, BNTrainingReducePublicDType::FLOAT32, 60010, 29, 29, 3, 36},
        {2, {64, 8192, 1}, BNTrainingReducePublicDType::FLOAT32, 60010, 228, 228, 64, 36},
        {2, {100000, 100000, 1}, BNTrainingReducePublicDType::FLOAT32, 60010, 2778, 2778, 5, 36},
        {3, {1, 512, 1638}, BNTrainingReducePublicDType::FLOAT32, 130011, 15, 15, 9, 35},
        {3, {31, 128, 2520}, BNTrainingReducePublicDType::FLOAT32, 130201, 6, 6, 4, 36},
        {3, {41, 290, 21392}, BNTrainingReducePublicDType::FLOAT32, 130012, 9, 9, 15744, 33},
        {3, {93, 3, 22448}, BNTrainingReducePublicDType::FLOAT32, 130102, 3, 3, 11224, 31},
        {3, {1, 240, 825411}, BNTrainingReducePublicDType::FLOAT32, 130122, 22929, 22929, 15744, 36},
        {3, {2, 64, 2457}, BNTrainingReducePublicDType::FLOAT32, 130201, 1, 1, 5, 26},
        {2, {8, 3, 1}, BNTrainingReducePublicDType::FLOAT16, 60010, 3, 3, 8, 1},
        {2, {32, 8, 1}, BNTrainingReducePublicDType::FLOAT16, 60010, 8, 8, 32, 1},
        {2, {10000, 3, 1}, BNTrainingReducePublicDType::FLOAT16, 60200, 1, 1, 656, 16},
        {2, {3807672, 63, 1}, BNTrainingReducePublicDType::FLOAT16, 60100, 105769, 105769, 196, 36},
        {2, {3465129, 8, 1}, BNTrainingReducePublicDType::FLOAT16, 60200, 1, 147, 656, 36},
        {2, {3, 1024, 1}, BNTrainingReducePublicDType::FLOAT16, 60010, 29, 29, 3, 36},
        {2, {64, 8192, 1}, BNTrainingReducePublicDType::FLOAT16, 60010, 228, 228, 52, 36},
        {2, {100000, 100000, 1}, BNTrainingReducePublicDType::FLOAT16, 60010, 2778, 2778, 4, 36},
        {3, {1, 512, 1638}, BNTrainingReducePublicDType::FLOAT16, 130011, 15, 15, 7, 35},
        {3, {31, 128, 2520}, BNTrainingReducePublicDType::FLOAT16, 130201, 6, 6, 4, 36},
        {3, {41, 290, 21392}, BNTrainingReducePublicDType::FLOAT16, 130012, 9, 9, 12592, 33},
        {3, {93, 3, 22448}, BNTrainingReducePublicDType::FLOAT16, 130102, 3, 3, 11224, 31},
        {3, {1, 240, 825411}, BNTrainingReducePublicDType::FLOAT16, 130012, 8, 8, 12592, 30},
        {3, {2, 64, 2457}, BNTrainingReducePublicDType::FLOAT16, 130201, 1, 1, 4, 32},
        {2, {8, 3, 1}, BNTrainingReducePublicDType::BFLOAT16, 60010, 3, 3, 8, 1},
        {2, {32, 8, 1}, BNTrainingReducePublicDType::BFLOAT16, 60010, 8, 8, 32, 1},
        {2, {10000, 3, 1}, BNTrainingReducePublicDType::BFLOAT16, 60200, 1, 1, 656, 16},
        {2, {3807672, 63, 1}, BNTrainingReducePublicDType::BFLOAT16, 60100, 105769, 105769, 196, 36},
        {2, {3465129, 8, 1}, BNTrainingReducePublicDType::BFLOAT16, 60200, 1, 147, 656, 36},
        {2, {3, 1024, 1}, BNTrainingReducePublicDType::BFLOAT16, 60010, 29, 29, 3, 36},
        {2, {64, 8192, 1}, BNTrainingReducePublicDType::BFLOAT16, 60010, 228, 228, 52, 36},
        {2, {100000, 100000, 1}, BNTrainingReducePublicDType::BFLOAT16, 60010, 2778, 2778, 4, 36},
        {3, {1, 512, 1638}, BNTrainingReducePublicDType::BFLOAT16, 130011, 15, 15, 7, 35},
        {3, {31, 128, 2520}, BNTrainingReducePublicDType::BFLOAT16, 130201, 6, 6, 4, 36},
        {3, {41, 290, 21392}, BNTrainingReducePublicDType::BFLOAT16, 130012, 9, 9, 12592, 33},
        {3, {93, 3, 22448}, BNTrainingReducePublicDType::BFLOAT16, 130102, 3, 3, 11224, 31},
        {3, {1, 240, 825411}, BNTrainingReducePublicDType::BFLOAT16, 130012, 8, 8, 12592, 30},
        {3, {2, 64, 2457}, BNTrainingReducePublicDType::BFLOAT16, 130201, 1, 1, 4, 32},
    };
    for (const auto& reference : references) {
        SCOPED_TRACE(reference.key);
        auto inputs = reference.rank == 2 ? MakeInputs({reference.shape[0], 1, 1, reference.shape[1]},
                                                       BNTrainingReducePublicFormat::NHWC) :
                                            MakeInputs({reference.shape[0], reference.shape[1], 1, reference.shape[2]},
                                                       BNTrainingReducePublicFormat::NCHW);
        inputs.coreNum = 36;
        inputs.ubSize = 253952;
        inputs.inputDtype = reference.dtype;
        const auto result = ComputeBNTrainingReducePublicTiling(inputs);
        ASSERT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
        const auto& td = result.tilingData.tbe;
        EXPECT_EQ(td.rank, reference.rank);
        EXPECT_EQ(td.schedule, reference.key / 100 % 10);
        EXPECT_EQ(td.blockAxis, reference.key / 10 % 10);
        EXPECT_EQ(td.ubAxis, reference.key % 10);
        EXPECT_EQ(td.blockAFactor, reference.blockA);
        EXPECT_EQ(td.blockRFactor, reference.blockR);
        EXPECT_EQ(td.ubFactor, reference.ub);
        EXPECT_EQ(result.blockDim, reference.blocks);
    }
}

} // namespace
} // namespace optiling
