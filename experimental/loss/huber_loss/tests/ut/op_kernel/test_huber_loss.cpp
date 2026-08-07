/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "huber_loss_tiling.h"
#ifdef DTYPE_PREDICTIONS
#undef DTYPE_PREDICTIONS
#endif

#define huber_loss huber_loss_float
#define DTYPE_PREDICTIONS float
#include "../../../op_kernel/huber_loss.cpp"
#undef DTYPE_PREDICTIONS
#undef huber_loss

#define huber_loss huber_loss_float16
#define DTYPE_PREDICTIONS half
#include "../../../op_kernel/huber_loss.cpp"
#undef DTYPE_PREDICTIONS
#undef huber_loss

#define huber_loss huber_loss_bfloat16
#define DTYPE_PREDICTIONS bfloat16_t
#include "../../../op_kernel/huber_loss.cpp"
#undef DTYPE_PREDICTIONS
#undef huber_loss

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {
constexpr uint32_t kWorkspaceFloatsPerCore = 8;
constexpr size_t kSystemWorkspaceBytes = 16UL * 1024UL * 1024UL;

struct HalfStorage {
    uint16_t value;
};

struct BFloat16Storage {
    uint16_t value;
};

uint16_t FloatToHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000;
    const uint32_t exponent = (bits >> 23) & 0xff;
    const uint32_t mantissa = bits & 0x7fffff;
    if (exponent == 0xff) {
        if (mantissa == 0) {
            return static_cast<uint16_t>(sign | 0x7c00);
        }
        const uint32_t payload = (mantissa >> 13) | 0x0200;
        return static_cast<uint16_t>(sign | 0x7c00 | payload);
    }

    const int32_t halfExponent = static_cast<int32_t>(exponent) - 112;
    if (halfExponent < -10) {
        return static_cast<uint16_t>(sign);
    }
    if (halfExponent <= 0) {
        const uint32_t significand = mantissa | 0x800000;
        const uint32_t shift = static_cast<uint32_t>(14 - halfExponent);
        uint32_t rounded = significand >> shift;
        const uint32_t remainderMask = (1U << shift) - 1;
        const uint32_t remainder = significand & remainderMask;
        const uint32_t halfway = 1U << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    if (halfExponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00);
    }

    uint32_t rounded = (static_cast<uint32_t>(halfExponent) << 10) | (mantissa >> 13);
    const uint32_t remainder = mantissa & 0x1fff;
    if (remainder > 0x1000 || (remainder == 0x1000 && (rounded & 1U) != 0)) {
        ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
}

float HalfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
    int32_t exponent = (value >> 10) & 0x1f;
    uint32_t mantissa = value & 0x03ff;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x03ff;
            bits = sign | (static_cast<uint32_t>(exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | (static_cast<uint32_t>(exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToBFloat16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t roundingBias = 0x7fff + ((bits >> 16) & 1);
    return static_cast<uint16_t>((bits + roundingBias) >> 16);
}

float BFloat16ToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

template <typename T, uint32_t reductionMode>
__global__ __aicore__ void HuberLossUtKernel(GM_ADDR predictions, GM_ADDR targets, GM_ADDR loss, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    HuberLossTilingData tilingData;
    InitTilingData(tiling, &tilingData);
    NsHuberLoss::KernelHuberLoss<T, reductionMode> op;
    op.Init(predictions, targets, loss, workspace, &tilingData);
    op.Process();
}

template <typename Storage>
struct KernelTraits;

template <>
struct KernelTraits<float> {
    using KernelType = float;
    static constexpr float kTolerance = 1e-5f;
    static float Quantize(float value) { return value; }
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        if (!values.empty()) {
            std::memcpy(address, values.data(), values.size() * sizeof(float));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        if (size != 0) {
            std::memcpy(values.data(), address, size * sizeof(float));
        }
        return values;
    }
};

template <>
struct KernelTraits<HalfStorage> {
    using KernelType = half;
    static constexpr float kTolerance = 2e-3f;
    static float Quantize(float value) { return HalfToFloat(FloatToHalf(value)); }
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t i = 0; i < values.size(); ++i) {
            const uint16_t value = FloatToHalf(values[i]);
            std::memcpy(address + i * sizeof(value), &value, sizeof(value));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t i = 0; i < size; ++i) {
            uint16_t value = 0;
            std::memcpy(&value, address + i * sizeof(value), sizeof(value));
            values[i] = HalfToFloat(value);
        }
        return values;
    }
};

template <>
struct KernelTraits<BFloat16Storage> {
    using KernelType = bfloat16_t;
    static constexpr float kTolerance = 1e-2f;
    static float Quantize(float value) { return BFloat16ToFloat(FloatToBFloat16(value)); }
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t i = 0; i < values.size(); ++i) {
            const uint16_t value = FloatToBFloat16(values[i]);
            std::memcpy(address + i * sizeof(value), &value, sizeof(value));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t i = 0; i < size; ++i) {
            uint16_t value = 0;
            std::memcpy(&value, address + i * sizeof(value), sizeof(value));
            values[i] = BFloat16ToFloat(value);
        }
        return values;
    }
};

template <typename Storage>
std::vector<float> Quantize(const std::vector<float>& values)
{
    std::vector<float> quantized(values.size());
    std::transform(values.begin(), values.end(), quantized.begin(), KernelTraits<Storage>::Quantize);
    return quantized;
}

std::vector<float> Golden(const std::vector<float>& predictions, const std::vector<float>& targets, float delta,
                          uint32_t reduction)
{
    std::vector<float> loss(predictions.size());
    float sum = 0.0f;
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float diff = predictions[i] - targets[i];
        const float absDiff = std::abs(diff);
        loss[i] = absDiff <= delta ? 0.5f * diff * diff : delta * (absDiff - 0.5f * delta);
        sum += loss[i];
    }
    if (reduction == HUBER_LOSS_REDUCTION_NONE) {
        return loss;
    }
    if (reduction == HUBER_LOSS_REDUCTION_MEAN) {
        sum = predictions.empty() ? std::numeric_limits<float>::quiet_NaN() :
                                    sum / static_cast<float>(predictions.size());
    }
    return {sum};
}

HuberLossTilingData BuildTiling(uint32_t total, uint32_t blockNum, uint32_t tileDataNum, float delta,
                               uint32_t reduction)
{
    HuberLossTilingData data{};
    const uint32_t small = total / blockNum;
    const uint32_t tailBlocks = total % blockNum;
    const uint32_t big = small + (tailBlocks == 0 ? 0 : 1);
    data.smallCoreDataNum = small;
    data.bigCoreDataNum = big;
    data.finalBigTileNum = big == 0 ? 0 : (big + tileDataNum - 1) / tileDataNum;
    data.finalSmallTileNum = small == 0 ? 0 : (small + tileDataNum - 1) / tileDataNum;
    data.tileDataNum = tileDataNum;
    data.smallTailDataNum = small == 0 ? 0 : small - (data.finalSmallTileNum - 1) * tileDataNum;
    data.bigTailDataNum = big == 0 ? 0 : big - (data.finalBigTileNum - 1) * tileDataNum;
    data.tailBlockNum = tailBlocks;
    data.blockNum = blockNum;
    data.workspaceFloatsPerCore = kWorkspaceFloatsPerCore;
    data.reduction = reduction;
    data.meanScale = total == 0 ? std::numeric_limits<float>::quiet_NaN() : 1.0f / static_cast<float>(total);
    data.delta = delta;
    return data;
}

template <typename Storage, uint32_t reductionMode>
void RunCase(const std::vector<float>& predictionsHost, const std::vector<float>& targetsHost, float delta,
             uint32_t blockNum = 1, uint32_t tileDataNum = 32, bool useProductionEntry = false)
{
    ASSERT_EQ(predictionsHost.size(), targetsHost.size());
    ASSERT_GT(blockNum, 0U);
    ASSERT_GT(tileDataNum, 0U);
    if (predictionsHost.empty()) {
        ASSERT_EQ(blockNum, 1U);
    } else {
        ASSERT_LE(blockNum, predictionsHost.size());
    }

    const size_t inputSize = predictionsHost.size();
    const size_t outputSize = reductionMode == HUBER_LOSS_REDUCTION_NONE ? inputSize : 1;
    const size_t inputBytes = std::max<size_t>(1, inputSize) * sizeof(Storage);
    const size_t outputBytes = std::max<size_t>(1, outputSize) * sizeof(Storage);
    const size_t userWorkspaceBytes = blockNum * kWorkspaceFloatsPerCore * sizeof(float);
    const size_t workspaceBytes = useProductionEntry && reductionMode != HUBER_LOSS_REDUCTION_NONE && blockNum > 1 ?
                                      kSystemWorkspaceBytes + userWorkspaceBytes :
                                      userWorkspaceBytes;
    uint8_t* predictions = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputBytes));
    uint8_t* targets = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputBytes));
    uint8_t* loss = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputBytes));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(workspaceBytes));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HuberLossTilingData)));
    ASSERT_NE(predictions, nullptr);
    ASSERT_NE(targets, nullptr);
    ASSERT_NE(loss, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    KernelTraits<Storage>::Write(predictions, predictionsHost);
    KernelTraits<Storage>::Write(targets, targetsHost);
    std::memset(loss, 0, outputBytes);
    std::memset(workspace, 0, workspaceBytes);
    const HuberLossTilingData tilingData =
        BuildTiling(static_cast<uint32_t>(inputSize), blockNum, tileDataNum, delta, reductionMode);
    std::memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    using KernelType = typename KernelTraits<Storage>::KernelType;
    if (useProductionEntry) {
        if constexpr (std::is_same<Storage, float>::value) {
            ICPU_RUN_KF((huber_loss_float<reductionMode>), blockNum, predictions, targets, loss, workspace, tiling);
        } else if constexpr (std::is_same<Storage, HalfStorage>::value) {
            ICPU_RUN_KF((huber_loss_float16<reductionMode>), blockNum, predictions, targets, loss, workspace, tiling);
        } else {
            static_assert(std::is_same<Storage, BFloat16Storage>::value, "unsupported production-entry storage");
            ICPU_RUN_KF((huber_loss_bfloat16<reductionMode>), blockNum, predictions, targets, loss, workspace, tiling);
        }
    } else {
        ICPU_RUN_KF((HuberLossUtKernel<KernelType, reductionMode>), blockNum, predictions, targets, loss, workspace,
                    tiling);
    }

    const std::vector<float> actual = KernelTraits<Storage>::Read(loss, outputSize);
    std::vector<float> expected =
        Golden(Quantize<Storage>(predictionsHost), Quantize<Storage>(targetsHost), delta, reductionMode);
    for (float& value : expected) {
        if (!std::isnan(value)) {
            value = KernelTraits<Storage>::Quantize(value);
        }
    }
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < outputSize; ++i) {
        if (std::isnan(expected[i])) {
            EXPECT_TRUE(std::isnan(actual[i])) << "index=" << i;
        } else if (std::isinf(expected[i])) {
            EXPECT_EQ(actual[i], expected[i]) << "index=" << i;
        } else {
            const float tolerance = KernelTraits<Storage>::kTolerance * std::max(1.0f, std::abs(expected[i]));
            EXPECT_NEAR(actual[i], expected[i], tolerance) << "index=" << i;
        }
    }

    AscendC::GmFree(predictions);
    AscendC::GmFree(targets);
    AscendC::GmFree(loss);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

const std::vector<float> kUnitDeltaPredictions = {-3.0f, -2.0f, -1.0f, -0.5f, 0.0f,
                                                   0.5f,  1.0f,  2.0f,  3.0f};
const std::vector<float> kUnitDeltaTargets(kUnitDeltaPredictions.size(), 0.0f);

TEST(HuberLossKernelTest, FloatToHalfUsesRoundToNearestEvenAndPreservesSpecialValues)
{
    EXPECT_EQ(FloatToHalf(0.0f), 0x0000);
    EXPECT_EQ(FloatToHalf(-0.0f), 0x8000);
    EXPECT_EQ(FloatToHalf(1.0f), 0x3c00);
    EXPECT_EQ(FloatToHalf(1.0f + std::ldexp(1.0f, -11)), 0x3c00);
    EXPECT_EQ(FloatToHalf(1.0f + 3.0f * std::ldexp(1.0f, -11)), 0x3c02);
    EXPECT_EQ(FloatToHalf(std::ldexp(1.0f, -24)), 0x0001);
    EXPECT_EQ(FloatToHalf(std::ldexp(1.0f, -25)), 0x0000);
    EXPECT_EQ(FloatToHalf(3.0f * std::ldexp(1.0f, -25)), 0x0002);
    EXPECT_EQ(FloatToHalf(65504.0f), 0x7bff);
    EXPECT_EQ(FloatToHalf(65520.0f), 0x7c00);
    EXPECT_EQ(FloatToHalf(std::numeric_limits<float>::infinity()), 0x7c00);
    EXPECT_EQ(FloatToHalf(-std::numeric_limits<float>::infinity()), 0xfc00);

    const uint16_t nan = FloatToHalf(std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(nan & 0x7c00, 0x7c00);
    EXPECT_NE(nan & 0x03ff, 0);
    EXPECT_TRUE(std::isnan(HalfToFloat(nan)));
}

TEST(HuberLossKernelTest, Float32NoneCoversBoundaryAndBothBranches)
{
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>(kUnitDeltaPredictions, kUnitDeltaTargets, 1.0f, 1, 32, true);
}

TEST(HuberLossKernelTest, Float32Mean)
{
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>(kUnitDeltaPredictions, kUnitDeltaTargets, 1.0f, 1, 32, true);
}

TEST(HuberLossKernelTest, Float32Sum)
{
    RunCase<float, HUBER_LOSS_REDUCTION_SUM>(kUnitDeltaPredictions, kUnitDeltaTargets, 1.0f, 1, 32, true);
}

const std::vector<float> kHalfPredictions = {-1.25f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f, 1.75f};
const std::vector<float> kHalfTargets(kHalfPredictions.size(), 0.25f);

TEST(HuberLossKernelTest, Float16NoneUsesCustomDelta)
{
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_NONE>(kHalfPredictions, kHalfTargets, 0.5f, 1, 32, true);
}

TEST(HuberLossKernelTest, Float16MeanUsesCustomDelta)
{
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_MEAN>(kHalfPredictions, kHalfTargets, 0.5f, 1, 32, true);
}

TEST(HuberLossKernelTest, Float16SumUsesCustomDelta)
{
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>(kHalfPredictions, kHalfTargets, 0.5f, 1, 32, true);
}

const std::vector<float> kBFloat16Predictions = {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f};
const std::vector<float> kBFloat16Targets(kBFloat16Predictions.size(), 0.5f);

TEST(HuberLossKernelTest, BFloat16NoneUsesCustomDelta)
{
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_NONE>(kBFloat16Predictions, kBFloat16Targets, 2.0f, 1, 32, true);
}

TEST(HuberLossKernelTest, BFloat16MeanUsesCustomDelta)
{
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>(kBFloat16Predictions, kBFloat16Targets, 2.0f, 1, 32, true);
}

TEST(HuberLossKernelTest, BFloat16SumUsesCustomDelta)
{
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_SUM>(kBFloat16Predictions, kBFloat16Targets, 2.0f, 1, 32, true);
}

TEST(HuberLossKernelTest, Float32NoneAcceptsPositiveInfiniteDeltaForFiniteInputs)
{
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>(kUnitDeltaPredictions, kUnitDeltaTargets,
                                              std::numeric_limits<float>::infinity());
}

TEST(HuberLossKernelTest, Float32NonePropagatesNanAndInfinityInputs)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>({nan, inf, -inf, inf}, {0.0f, 0.0f, 0.0f, inf}, 1.0f,
                                              1, 32, true);
}

std::pair<std::vector<float>, std::vector<float>> MakeMultiCoreInputs(size_t inputSize = 257)
{
    std::vector<float> predictions(inputSize);
    std::vector<float> targets(inputSize);
    for (size_t i = 0; i < predictions.size(); ++i) {
        predictions[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.125f;
        targets[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    }
    return {predictions, targets};
}

TEST(HuberLossKernelTest, Float32NoneHandlesUnevenMultiCoreAndMultipleTiles)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>(inputs.first, inputs.second, 1.0f, 4, 32);
}

TEST(HuberLossKernelTest, VectorMaskCoversMultipleRepeatsAndPartialTail)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>(inputs.first, inputs.second, 1.0f, 1, 128, true);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>(inputs.first, inputs.second, 0.75f, 1, 128, true);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>(inputs.first, inputs.second, 1.5f, 1, 128, true);
}

TEST(HuberLossKernelTest, VectorMaskCoversCrossRepeatPartialTail)
{
    const auto inputs = MakeMultiCoreInputs(223);
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>(inputs.first, inputs.second, 1.0f, 1, 128, true);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>(inputs.first, inputs.second, 0.75f, 1, 128, true);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>(inputs.first, inputs.second, 1.5f, 1, 128, true);
}

TEST(HuberLossKernelTest, Float32MeanHandlesUnevenMultiCoreAndMultipleTiles)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>(inputs.first, inputs.second, 1.0f, 4, 32);
}

TEST(HuberLossKernelTest, ProductionEntryMeanUsesUserWorkspaceAfterSystemPrefix)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>(inputs.first, inputs.second, 1.0f, 4, 32, true);
}

TEST(HuberLossKernelTest, ProductionEntrySumUsesIndependentReductionTemporaryBuffers)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_SUM>(inputs.first, inputs.second, 1.0f, 4, 32, true);
}

TEST(HuberLossKernelTest, Float32SumHandlesUnevenMultiCoreAndMultipleTiles)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<float, HUBER_LOSS_REDUCTION_SUM>(inputs.first, inputs.second, 1.0f, 4, 32);
}

TEST(HuberLossKernelTest, ProductionEntryFloat16SumHandlesUnevenMultiCoreAndMultipleTiles)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>(inputs.first, inputs.second, 0.75f, 4, 32, true);
}

TEST(HuberLossKernelTest, ProductionEntryBFloat16MeanHandlesUnevenMultiCoreAndMultipleTiles)
{
    const auto inputs = MakeMultiCoreInputs();
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>(inputs.first, inputs.second, 1.5f, 4, 32, true);
}

TEST(HuberLossKernelTest, ScalarSupportsEveryReduction)
{
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>({2.0f}, {0.5f}, 1.0f);
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>({2.0f}, {0.5f}, 1.0f);
    RunCase<float, HUBER_LOSS_REDUCTION_SUM>({2.0f}, {0.5f}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_NONE>({2.0f}, {0.5f}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_MEAN>({2.0f}, {0.5f}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>({2.0f}, {0.5f}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_NONE>({2.0f}, {0.5f}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>({2.0f}, {0.5f}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_SUM>({2.0f}, {0.5f}, 1.0f);
}

TEST(HuberLossKernelTest, EmptyNoneProducesNoElements)
{
    RunCase<float, HUBER_LOSS_REDUCTION_NONE>({}, {}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_NONE>({}, {}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_NONE>({}, {}, 1.0f);
}

TEST(HuberLossKernelTest, EmptySumIsZero)
{
    RunCase<float, HUBER_LOSS_REDUCTION_SUM>({}, {}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_SUM>({}, {}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_SUM>({}, {}, 1.0f);
}

TEST(HuberLossKernelTest, EmptyMeanIsNan)
{
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f);
}

TEST(HuberLossKernelTest, ProductionEntryEmptyMeanIsNan)
{
    RunCase<float, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f, 1, 32, true);
    RunCase<HalfStorage, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f, 1, 32, true);
    RunCase<BFloat16Storage, HUBER_LOSS_REDUCTION_MEAN>({}, {}, 1.0f, 1, 32, true);
}
} // namespace
