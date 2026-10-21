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
#define BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC
#include "../../../../op_kernel/arch35/bn_training_reduce_short_c1_core.h"
#undef BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC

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

TEST(BNTrainingReduceTilingTest, KeepsGroupPartialsScaledUntilFinalReduction)
{
    auto inputs = MakeInputs({32, 8, 64, 64}, BNTrainingReducePublicFormat::NCHW);
    inputs.systemWorkspaceSize = 4096;

    const auto nonDeterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(nonDeterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(nonDeterministicResult.tilingKey,
              static_cast<int64_t>(BNTrainingReduceTilingKey::DETERMINISTIC_GROUP_TAIL_R));
    EXPECT_GT(nonDeterministicResult.workspaceSize, inputs.systemWorkspaceSize);

    inputs.deterministic = true;
    const auto deterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(deterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey,
              static_cast<int64_t>(BNTrainingReduceTilingKey::DETERMINISTIC_GROUP_TAIL_R));
    EXPECT_EQ(deterministicResult.blockDim, nonDeterministicResult.blockDim);
    EXPECT_EQ(deterministicResult.tilingData.rGroupCnt, nonDeterministicResult.tilingData.rGroupCnt);
    EXPECT_EQ(deterministicResult.workspaceSize, nonDeterministicResult.workspaceSize);
}

TEST(BNTrainingReduceTilingTest, ShortChannelPacketRouteStaysWithinItsReductionBounds)
{
    BNTrainingReduceTilingData td{};
    td.axisNum = 2;
    td.axisShape[0] = 1;
    td.axisStride[1] = 1;
    td.usedCoreNum = 1;
    for (int64_t reduction : {7, 8, 15, 16}) {
        td.axisShape[1] = reduction;
        td.axisStride[0] = reduction;
        EXPECT_EQ(NsBNTrainingReduce::ShortC1PacketEligible<true>(td), reduction >= 8 && reduction < 16);
        EXPECT_FALSE(NsBNTrainingReduce::ShortC1PacketEligible<false>(td));
    }
    td.axisShape[1] = 8;
    td.axisStride[0] = 8;
    td.axisShape[0] = 2;
    EXPECT_FALSE(NsBNTrainingReduce::ShortC1PacketEligible<true>(td));
    td.axisShape[0] = 1;
    td.usedCoreNum = 0;
    EXPECT_FALSE(NsBNTrainingReduce::ShortC1PacketEligible<true>(td));
}

TEST(BNTrainingReduceTilingTest, ShortChannelPacketPreservesCancellationAndScalarRemainder)
{
    const float input[] = {1.0e8F, 1.0F, -1.0e8F, 1.0F, -1.0e8F, 1.0F, 1.0e8F, 1.0F, 2.0F};
    float sum = 0.0F;
    float squareSum = 0.0F;
    NsBNTrainingReduce::ShortC1PacketAccumulate(input, &sum, &squareSum, 8);
    EXPECT_FLOAT_EQ(sum, 4.0F);
    EXPECT_FLOAT_EQ(squareSum, 4.0e16F);
    NsBNTrainingReduce::ShortC1PacketAccumulate(input, &sum, &squareSum, 9);
    EXPECT_FLOAT_EQ(sum, 6.0F);
    EXPECT_FLOAT_EQ(squareSum, 4.0e16F);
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

} // namespace
} // namespace optiling
