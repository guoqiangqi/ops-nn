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
#include "../../../op_kernel/huber_loss.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {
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
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
    const uint32_t mantissa = (bits >> 13) & 0x3ff;
    if (exponent <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | mantissa);
}

float HalfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1f;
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
            bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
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

template <typename T>
__global__ __aicore__ void HuberLossUtKernel(GM_ADDR input, GM_ADDR target, GM_ADDR output, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    HuberLossTilingData tilingData;
    InitTilingData(tiling, &tilingData);
    NsHuberLoss::KernelHuberLoss<T> op;
    op.Init(input, target, output, workspace, &tilingData);
    op.Process();
}

template <typename Storage>
struct KernelTraits;

template <>
struct KernelTraits<float> {
    using KernelType = float;
    static constexpr float kTolerance = 1e-5f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        std::memcpy(address, values.data(), values.size() * sizeof(float));
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        std::memcpy(values.data(), address, size * sizeof(float));
        return values;
    }
};

template <>
struct KernelTraits<HalfStorage> {
    using KernelType = half;
    static constexpr float kTolerance = 2e-2f;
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
    static constexpr float kTolerance = 8e-2f;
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

std::vector<float> Golden(const std::vector<float>& input, const std::vector<float>& target, float delta)
{
    std::vector<float> loss(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const float diff = input[i] - target[i];
        const float absDiff = std::abs(diff);
        loss[i] = absDiff <= delta ? 0.5f * diff * diff : delta * (absDiff - 0.5f * delta);
    }
    return loss;
}

// alignElements 为核切分粒度（host 侧真实取值为 512B/elemBytes）。
// 默认取 1，使小 shape 用例仍能按元素细粒度切分出多核，覆盖 kernel 的通用切分与夹取逻辑。
HuberLossTilingData BuildTiling(uint32_t total, uint32_t blockNum, uint32_t tileDataNum, float delta,
                                int32_t reduction, uint32_t alignElements = 1)
{
    HuberLossTilingData data{};
    const uint32_t alignedBlocks = (total + alignElements - 1) / alignElements;
    const uint32_t blocksPerCore = alignedBlocks / blockNum;
    const uint32_t tailBlocks = alignedBlocks % blockNum;
    const uint32_t small = blocksPerCore * alignElements;
    const uint32_t big = small + (tailBlocks == 0 ? 0 : alignElements);
    data.smallCoreDataNum = small;
    data.bigCoreDataNum = big;
    data.coreAlignElements = alignElements;
    data.finalBigTileNum = big == 0 ? 0 : (big + tileDataNum - 1) / tileDataNum;
    data.finalSmallTileNum = small == 0 ? 0 : (small + tileDataNum - 1) / tileDataNum;
    data.tileDataNum = tileDataNum;
    data.smallTailDataNum = small == 0 ? 0 : small - (data.finalSmallTileNum - 1) * tileDataNum;
    data.bigTailDataNum = big == 0 ? 0 : big - (data.finalBigTileNum - 1) * tileDataNum;
    data.tailBlockNum = tailBlocks;
    data.totalDataNum = total;
    data.blockBytes = 32;
    data.delta = delta;
    data.reduction = reduction;
    return data;
}

template <typename Storage>
void RunCase(const std::vector<float>& inputHost, const std::vector<float>& targetHost, float delta,
             int32_t reduction = 0, uint32_t blockNum = 1, uint32_t tileDataNum = 32,
             uint32_t alignElements = 1)
{
    ASSERT_EQ(inputHost.size(), targetHost.size());
    ASSERT_FALSE(inputHost.empty());
    ASSERT_LE(blockNum, inputHost.size());
    const size_t size = inputHost.size();
    const size_t bytes = size * sizeof(Storage);
    uint8_t* input = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* target = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    const size_t outputBytes = reduction == 0 ? bytes : sizeof(Storage);
    uint8_t* output = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(std::max(outputBytes, sizeof(uint32_t))));
    // workspace 用户区布局与 host 一致：每核 sync region（2×32B=64B）+ 归约槽（8 float=32B）= 96B。
    // 910B3 上 SyncAll 需要 workspace sync region（与 smooth_l1_loss_v2 一致）。
    constexpr uint64_t kSyncBytesPerCore = 2U * 32U;
    const size_t workspaceBytes = static_cast<size_t>(blockNum) * (kSyncBytesPerCore + 8U * sizeof(float));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(std::max(workspaceBytes, sizeof(uint32_t))));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HuberLossTilingData)));
    ASSERT_NE(input, nullptr);
    ASSERT_NE(target, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    KernelTraits<Storage>::Write(input, inputHost);
    KernelTraits<Storage>::Write(target, targetHost);
    std::memset(output, 0, std::max(outputBytes, sizeof(uint32_t)));
    const HuberLossTilingData tilingData = BuildTiling(static_cast<uint32_t>(size), blockNum, tileDataNum, delta,
                                                       reduction, alignElements);
    std::memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    using KernelType = typename KernelTraits<Storage>::KernelType;
    ICPU_RUN_KF((HuberLossUtKernel<KernelType>), blockNum, input, target, output, workspace, tiling);

    const std::vector<float> golden = Golden(inputHost, targetHost, delta);
    const std::vector<float> actual = KernelTraits<Storage>::Read(output, reduction == 0 ? size : 1);
    const float expected =
        reduction == 0 ? actual[0] : (reduction == 1
                                          ? std::accumulate(golden.begin(), golden.end(), 0.0f) /
                                                static_cast<float>(golden.size())
                                          : std::accumulate(golden.begin(), golden.end(), 0.0f));
    if (reduction == 0) {
        for (size_t i = 0; i < size; ++i) {
            EXPECT_NEAR(actual[i], golden[i], KernelTraits<Storage>::kTolerance) << "index=" << i;
        }
    } else {
        EXPECT_NEAR(actual[0], expected, KernelTraits<Storage>::kTolerance) << "reduction=" << reduction;
    }

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST(HuberLossKernelTest, Float32CoversBoundaryAndBothBranches)
{
    RunCase<float>({-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 1.0f);
}

// 非零 target 的逐元素路径：e = {-2.25, -0.75, 1.0, 0.5, -1.5, 3.0, -0.25}，覆盖 >、<、= 三种关系。
TEST(HuberLossKernelTest, Float32CoversNonZeroTarget)
{
    RunCase<float>({-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f},
                   {0.25f, -0.25f, -1.5f, -0.5f, 2.0f, -2.0f, 2.25f}, 1.0f);
}

// 低精度路径必须使用非零 target，否则 input-target 相减缺失这类错误会被掩盖。
// e = {-1.75, -0.25, -0.5, 1.0, 1.25}，相对 delta=0.5 覆盖 >、<、= 三种关系。
TEST(HuberLossKernelTest, Float16UsesCustomDelta)
{
    RunCase<HalfStorage>({-1.5f, -0.5f, 0.0f, 0.5f, 1.5f}, {0.25f, -0.25f, 0.5f, -0.5f, 0.25f}, 0.5f);
}

// e = {-4.0, 0.0, 2.0, 3.0, 2.5}，相对 delta=2.0 覆盖 >、<、= 三种关系。
TEST(HuberLossKernelTest, BFloat16UsesCustomDelta)
{
    RunCase<BFloat16Storage>({-3.0f, -2.0f, 0.0f, 2.0f, 3.0f}, {1.0f, -2.0f, -2.0f, -1.0f, 0.5f}, 2.0f);
}

TEST(HuberLossKernelTest, Float32HandlesUnevenMultiCoreAndMultipleTiles)
{
    std::vector<float> input(257);
    std::vector<float> target(257);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.125f;
        target[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    }
    RunCase<float>(input, target, 1.0f, 0, 4, 64);
}

TEST(HuberLossKernelTest, Float32HandlesVectorAlignedFullTileAndTail)
{
    std::vector<float> input(97);
    std::vector<float> target(97);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f;
        target[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }
    RunCase<float>(input, target, 1.0f, 0, 1, 64);
}

TEST(HuberLossKernelTest, Float16HandlesOneElement)
{
    RunCase<HalfStorage>({2.0f}, {0.5f}, 1.0f);
}

TEST(HuberLossKernelTest, Float32SumSingleCore)
{
    RunCase<float>({-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 1.0f, 2);
}

TEST(HuberLossKernelTest, Float32MeanSingleCore)
{
    RunCase<float>({-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 1.0f, 1);
}

TEST(HuberLossKernelTest, Float32SumMultiCoreUneven)
{
    std::vector<float> input(257);
    std::vector<float> target(257);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.125f;
        target[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    }
    RunCase<float>(input, target, 1.0f, 2, 4, 64);
}

TEST(HuberLossKernelTest, Float32MeanMultiCoreUneven)
{
    std::vector<float> input(257);
    std::vector<float> target(257);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.125f;
        target[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    }
    RunCase<float>(input, target, 1.0f, 1, 4, 64);
}

TEST(HuberLossKernelTest, Float16SumMultiCore)
{
    std::vector<float> input(130);
    std::vector<float> target(130);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.25f;
        target[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f;
    }
    RunCase<HalfStorage>(input, target, 1.0f, 2, 3, 32);
}

TEST(HuberLossKernelTest, BFloat16MeanMultiCore)
{
    std::vector<float> input(200);
    std::vector<float> target(200);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.5f;
        target[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
    }
    RunCase<BFloat16Storage>(input, target, 2.0f, 1, 4, 32);
}

// 512B 对齐切分（float 粒度 128 元素）：300 个元素分 2 核 -> 对齐块数 3，
// 核 0 得 2 块(256)、核 1 得 1 块但被夹取为 44，覆盖尾块夹取路径。
TEST(HuberLossKernelTest, Float32Aligned512BSplitClampsTailCore)
{
    std::vector<float> input(300);
    std::vector<float> target(300);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.25f;
        target[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.5f;
    }
    RunCase<float>(input, target, 1.0f, 0, 2, 256, 128);
    RunCase<float>(input, target, 1.0f, 1, 2, 256, 128);
    RunCase<float>(input, target, 1.0f, 2, 2, 256, 128);
}

// 空张量：PyTorch 语义下 mean 为 NaN（0/0），sum 为 0。
void RunEmptyReductionCase(int32_t reduction)
{
    constexpr uint32_t kTileDataNum = 32;
    uint8_t* input = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(float)));
    uint8_t* target = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(float)));
    uint8_t* output = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(float)));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(2U * 32U + 8U * sizeof(float)));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HuberLossTilingData)));
    ASSERT_NE(input, nullptr);
    ASSERT_NE(target, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    std::memset(input, 0, sizeof(float));
    std::memset(target, 0, sizeof(float));
    std::memset(output, 0, sizeof(float));
    const HuberLossTilingData tilingData = BuildTiling(0U, 1U, kTileDataNum, 1.0f, reduction);
    std::memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((HuberLossUtKernel<float>), 1, input, target, output, workspace, tiling);

    float result = 0.0f;
    std::memcpy(&result, output, sizeof(result));
    if (reduction == 1) {
        EXPECT_TRUE(std::isnan(result));
    } else {
        EXPECT_FLOAT_EQ(result, 0.0f);
    }

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST(HuberLossKernelTest, EmptyTensorMeanIsNaN)
{
    RunEmptyReductionCase(1);
}

TEST(HuberLossKernelTest, EmptyTensorSumIsZero)
{
    RunEmptyReductionCase(2);
}
} // namespace
