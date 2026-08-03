/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "tikicpulib.h"
#include "../../../op_kernel/heaviside.h"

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
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xffU) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffU;
    if (exponent <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U | (mantissa == 0 ? 0U : 0x0200U));
    }
    uint32_t roundedMantissa = mantissa + 0x00001000U;
    if ((roundedMantissa & 0x00800000U) != 0U) {
        roundedMantissa = 0;
        ++exponent;
        if (exponent >= 31) {
            return static_cast<uint16_t>(sign | 0x7c00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10U) | (roundedMantissa >> 13U));
}

float HalfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000U) << 16U;
    const uint32_t exponent = (value >> 10U) & 0x1fU;
    const uint32_t mantissa = value & 0x03ffU;
    uint32_t bits = 0;
    if (exponent == 0) {
        bits = sign;
    } else if (exponent == 31) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        bits = sign | ((exponent + 127U - 15U) << 23U) | (mantissa << 13U);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToBFloat16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t roundingBias = 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>((bits + roundingBias) >> 16U);
}

float BFloat16ToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

template <typename T>
__global__ __aicore__ void HeavisideVectorUtKernel(GM_ADDR x, GM_ADDR values, GM_ADDR y, GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    (void)workspace;
    HeavisideTilingData tilingData;
    InitTilingData(tiling, &tilingData);
    NsHeaviside::KernelHeaviside<T> op;
    op.Init(x, values, y, &tilingData);
    op.Process();
}

template <typename T, typename MidT>
__global__ __aicore__ void HeavisideUpcastUtKernel(GM_ADDR x, GM_ADDR values, GM_ADDR y, GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    (void)workspace;
    HeavisideTilingData tilingData;
    InitTilingData(tiling, &tilingData);
    NsHeaviside::KernelHeavisideUpcast<T, MidT> op;
    op.Init(x, values, y, &tilingData);
    op.Process();
}

template <typename T>
__global__ __aicore__ void HeavisideScalarUtKernel(GM_ADDR x, GM_ADDR values, GM_ADDR y, GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    (void)workspace;
    HeavisideTilingData tilingData;
    InitTilingData(tiling, &tilingData);
    NsHeaviside::KernelHeavisideScalar<T> op;
    op.Init(x, values, y, &tilingData);
    op.Process();
}

template <typename Storage>
struct KernelTraits;

template <>
struct KernelTraits<float> {
    using KernelType = float;
    static constexpr int64_t TILE_LENGTH = 64;
    static constexpr float TOLERANCE = 1e-6f;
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
    static constexpr int64_t TILE_LENGTH = 128;
    static constexpr float TOLERANCE = 1e-3f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t index = 0; index < values.size(); ++index) {
            const uint16_t converted = FloatToHalf(values[index]);
            std::memcpy(address + index * sizeof(converted), &converted, sizeof(converted));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t index = 0; index < size; ++index) {
            uint16_t converted = 0;
            std::memcpy(&converted, address + index * sizeof(converted), sizeof(converted));
            values[index] = HalfToFloat(converted);
        }
        return values;
    }
};

template <>
struct KernelTraits<BFloat16Storage> {
    using KernelType = bfloat16_t;
    static constexpr int64_t TILE_LENGTH = 64;
    static constexpr float TOLERANCE = 1e-2f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t index = 0; index < values.size(); ++index) {
            const uint16_t converted = FloatToBFloat16(values[index]);
            std::memcpy(address + index * sizeof(converted), &converted, sizeof(converted));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t index = 0; index < size; ++index) {
            uint16_t converted = 0;
            std::memcpy(&converted, address + index * sizeof(converted), sizeof(converted));
            values[index] = BFloat16ToFloat(converted);
        }
        return values;
    }
};

template <>
struct KernelTraits<int8_t> {
    using KernelType = int8_t;
    static constexpr int64_t TILE_LENGTH = 128;
    static constexpr float TOLERANCE = 0.0f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t index = 0; index < values.size(); ++index) {
            const int8_t converted = static_cast<int8_t>(values[index]);
            std::memcpy(address + index * sizeof(converted), &converted, sizeof(converted));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t index = 0; index < size; ++index) {
            int8_t converted = 0;
            std::memcpy(&converted, address + index * sizeof(converted), sizeof(converted));
            values[index] = static_cast<float>(converted);
        }
        return values;
    }
};

template <>
struct KernelTraits<int32_t> {
    using KernelType = int32_t;
    static constexpr int64_t TILE_LENGTH = 8;
    static constexpr float TOLERANCE = 0.0f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t index = 0; index < values.size(); ++index) {
            const int32_t converted = static_cast<int32_t>(values[index]);
            std::memcpy(address + index * sizeof(converted), &converted, sizeof(converted));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t index = 0; index < size; ++index) {
            int32_t converted = 0;
            std::memcpy(&converted, address + index * sizeof(converted), sizeof(converted));
            values[index] = static_cast<float>(converted);
        }
        return values;
    }
};

template <>
struct KernelTraits<int64_t> {
    using KernelType = int64_t;
    static constexpr int64_t TILE_LENGTH = 4;
    static constexpr float TOLERANCE = 0.0f;
    static void Write(uint8_t* address, const std::vector<float>& values)
    {
        for (size_t index = 0; index < values.size(); ++index) {
            const int64_t converted = static_cast<int64_t>(values[index]);
            std::memcpy(address + index * sizeof(converted), &converted, sizeof(converted));
        }
    }
    static std::vector<float> Read(const uint8_t* address, size_t size)
    {
        std::vector<float> values(size);
        for (size_t index = 0; index < size; ++index) {
            int64_t converted = 0;
            std::memcpy(&converted, address + index * sizeof(converted), sizeof(converted));
            values[index] = static_cast<float>(converted);
        }
        return values;
    }
};

std::vector<float> Golden(const std::vector<float>& x, const std::vector<float>& values)
{
    std::vector<float> result(x.size());
    for (size_t index = 0; index < x.size(); ++index) {
        result[index] = x[index] > 0.0f ? 1.0f : (x[index] < 0.0f ? 0.0f : values[index]);
    }
    return result;
}

template <typename Storage>
void RunCase(const std::vector<float>& xHost, const std::vector<float>& valuesHost, uint32_t blockNum = 1)
{
    ASSERT_EQ(xHost.size(), valuesHost.size());
    ASSERT_GT(blockNum, 0U);
    ASSERT_TRUE(xHost.empty() || blockNum <= xHost.size());

    const size_t size = xHost.size();
    const size_t dataBytes = std::max<size_t>(size * sizeof(Storage), 32U);
    auto* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(dataBytes));
    auto* values = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(dataBytes));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(dataBytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HeavisideTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(values, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    KernelTraits<Storage>::Write(x, xHost);
    KernelTraits<Storage>::Write(values, valuesHost);
    std::memset(y, 0, dataBytes);

    HeavisideTilingData tilingData{};
    tilingData.formerNum = size == 0 ? 0 : static_cast<int64_t>(blockNum - 1U);
    tilingData.formerLength = size == 0 ? 0 :
                                          static_cast<int64_t>((size + blockNum - 1U) / static_cast<size_t>(blockNum));
    tilingData.tailLength = size == 0 ? 0 : static_cast<int64_t>(size) - tilingData.formerNum * tilingData.formerLength;
    tilingData.tileLength = KernelTraits<Storage>::TILE_LENGTH;
    std::memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if constexpr (std::is_same_v<Storage, float> || std::is_same_v<Storage, HalfStorage>) {
        ICPU_RUN_KF((HeavisideVectorUtKernel<typename KernelTraits<Storage>::KernelType>), blockNum, x, values, y,
                    workspace, tiling);
    } else if constexpr (std::is_same_v<Storage, BFloat16Storage>) {
        ICPU_RUN_KF((HeavisideUpcastUtKernel<bfloat16_t, float>), blockNum, x, values, y, workspace, tiling);
    } else if constexpr (std::is_same_v<Storage, int8_t>) {
        ICPU_RUN_KF((HeavisideUpcastUtKernel<int8_t, half>), blockNum, x, values, y, workspace, tiling);
    } else {
        ICPU_RUN_KF((HeavisideScalarUtKernel<typename KernelTraits<Storage>::KernelType>), blockNum, x, values, y,
                    workspace, tiling);
    }

    const std::vector<float> actual = KernelTraits<Storage>::Read(y, size);
    const std::vector<float> expected = Golden(xHost, valuesHost);
    for (size_t index = 0; index < size; ++index) {
        EXPECT_NEAR(actual[index], expected[index], KernelTraits<Storage>::TOLERANCE) << "index=" << index;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(values);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

std::vector<float> MakeValues(size_t size)
{
    std::vector<float> values(size);
    for (size_t index = 0; index < size; ++index) {
        values[index] = static_cast<float>(static_cast<int32_t>(index % 11U) - 5);
    }
    return values;
}

TEST(HeavisideKernelTest, FloatHandlesSpecialValuesAcrossTilesAndCores)
{
    std::vector<float> x(129, -2.0f);
    std::vector<float> values = MakeValues(x.size());
    x[0] = -2.0f;
    x[1] = 3.0f;
    x[2] = 0.0f;
    x[3] = -0.0f;
    x[4] = std::numeric_limits<float>::quiet_NaN();
    values[2] = 17.0f;
    values[3] = 18.0f;
    values[4] = 19.0f;
    RunCase<float>(x, values, 2);
}

TEST(HeavisideKernelTest, Float16HandlesUnalignedTail)
{
    std::vector<float> x(129, -1.0f);
    std::vector<float> values = MakeValues(x.size());
    x[0] = -2.0f;
    x[1] = 3.0f;
    x[2] = 0.0f;
    x[3] = -0.0f;
    RunCase<HalfStorage>(x, values);
}

TEST(HeavisideKernelTest, BFloat16HandlesUnalignedTail)
{
    std::vector<float> x(65, -1.0f);
    std::vector<float> values = MakeValues(x.size());
    x[0] = -2.0f;
    x[1] = 3.0f;
    x[2] = 0.0f;
    x[3] = -0.0f;
    RunCase<BFloat16Storage>(x, values);
}

TEST(HeavisideKernelTest, Int8HandlesUnalignedTail)
{
    std::vector<float> x(129, -1.0f);
    std::vector<float> values = MakeValues(x.size());
    x[0] = -2.0f;
    x[1] = 3.0f;
    x[2] = 0.0f;
    RunCase<int8_t>(x, values);
}

TEST(HeavisideKernelTest, Int32UsesScalarPath)
{
    RunCase<int32_t>({-2.0f, 3.0f, 0.0f, -0.0f}, {7.0f, 8.0f, 9.0f, 10.0f});
}

TEST(HeavisideKernelTest, Int64UsesScalarPath)
{
    RunCase<int64_t>({-2.0f, 3.0f, 0.0f, -0.0f}, {7.0f, 8.0f, 9.0f, 10.0f});
}

TEST(HeavisideKernelTest, EmptyTensorDoesNotProcessData) { RunCase<float>({}, {}); }

} // namespace
