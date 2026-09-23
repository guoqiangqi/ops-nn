/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include "data_utils.h"
#include "kernel_ut_data_executor.h"
#include "kernel_ut_data_helper.h"
#include "tikicpulib.h"

#define __FAST_GELU_V2_TILING_KEY_H__
#include "../../../../op_kernel/arch35/fast_gelu_v2_tiling_data.h"
#include "../../../../op_kernel/arch35/fast_gelu_v2.h"

template <typename T, int BUFFER_MODE>
static void FastGeluV2Kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* tilingData = reinterpret_cast<const FastGeluV2TilingData*>(tiling);
    NsFastGeluV2::FastGeluV2<T, BUFFER_MODE> op;
    op.Init(x, y, tilingData);
    op.Process();
}

namespace {

struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(ptr);
        }
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

template <typename T>
float ToFloat(T value)
{
    return static_cast<float>(value);
}

template <>
float ToFloat<bfloat16_t>(bfloat16_t value)
{
    uint16_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    uint32_t fp32Raw = static_cast<uint32_t>(raw) << 16;
    float result = 0.0f;
    std::memcpy(&result, &fp32Raw, sizeof(result));
    return result;
}

template <typename T>
void AssertGolden(const std::vector<T>& actual, const std::vector<T>& golden)
{
    const float tolerance = std::is_same_v<T, float> ? 1.0e-4f : (std::is_same_v<T, bfloat16_t> ? 4.0e-3f : 1.0e-3f);
    ASSERT_EQ(actual.size(), golden.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const float output = ToFloat(actual[i]);
        const float expected = ToFloat(golden[i]);
        if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(output)) << "index=" << i;
        } else if (std::isinf(expected)) {
            EXPECT_EQ(output, expected) << "index=" << i;
        } else if (expected == 0.0f) {
            EXPECT_EQ(output, expected) << "index=" << i;
            EXPECT_EQ(std::signbit(output), std::signbit(expected)) << "index=" << i;
        } else {
            EXPECT_NEAR(output, expected, tolerance + tolerance * std::fabs(expected)) << "index=" << i;
        }
    }
}

class FastGeluV2KernelTest : public testing::Test {
protected:
    static void TearDownTestCase() { kernel_ut::CleanGeneratedBinFiles("./fast_gelu_v2_data"); }
};

template <typename T, int BUFFER_MODE>
void RunCase(const std::string& name, const std::string& dtype, int64_t count, uint32_t blockDim, int64_t ubFactor,
             const std::string& scenario = "random")
{
    kernel_ut::SetupTestEnvironment("activation/fast_gelu_v2/tests/ut/op_kernel/fast_gelu_v2_data",
                                    "fast_gelu_v2_data");
    ASSERT_TRUE(kernel_ut::RunGenData("./fast_gelu_v2_data", {name, dtype, std::to_string(count), scenario}));
    const std::string path = kernel_ut::GetTestWorkDir() + "/fast_gelu_v2_data/";
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    GmBuffer x(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    GmBuffer y(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(FastGeluV2TilingData))));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    size_t fileSize = bytes;
    ASSERT_TRUE(ReadFile(path + name + "_input.bin", fileSize, x.get(), bytes));

    auto* tilingData = reinterpret_cast<FastGeluV2TilingData*>(tiling.get());
    std::memset(tilingData, 0, sizeof(*tilingData));
    tilingData->totalNum = count;
    tilingData->blockFactor = count / blockDim;
    tilingData->formerCoreNum = count % blockDim;
    tilingData->usedCoreNum = blockDim;
    tilingData->ubFactor = ubFactor;

    auto kernel = [](GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR ws, GM_ADDR td) {
        FastGeluV2Kernel<T, BUFFER_MODE>(xAddr, yAddr, ws, td);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, x.get(), y.get(), workspace.get(), tiling.get());

    std::vector<T> actual(static_cast<size_t>(count));
    std::memcpy(actual.data(), y.get(), bytes);
    std::vector<T> golden(static_cast<size_t>(count));
    fileSize = bytes;
    ASSERT_TRUE(ReadFile(path + name + "_golden.bin", fileSize, golden.data(), bytes));
    AssertGolden(actual, golden);
}

TEST_F(FastGeluV2KernelTest, Fp32SingleBufferNonAlignedTail)
{
    RunCase<float, 0>("fp32_single_tail", "float32", 131, 1, 64);
}

TEST_F(FastGeluV2KernelTest, Fp16DoubleBufferMulticoreBalancedRemainder)
{
    RunCase<half, 1>("fp16_double_multicore", "float16", 257, 4, 64);
}

TEST_F(FastGeluV2KernelTest, Bf16DoubleBufferLargeShape)
{
    RunCase<bfloat16_t, 1>("bf16_double_large", "bfloat16", 515, 8, 64);
}

TEST_F(FastGeluV2KernelTest, Fp32SpecialValuesAndSignedZero)
{
    RunCase<float, 0>("fp32_special", "float32", 67, 1, 64, "special");
}

} // namespace
