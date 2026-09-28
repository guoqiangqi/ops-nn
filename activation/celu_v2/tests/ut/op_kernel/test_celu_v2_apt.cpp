/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "../../../op_kernel/arch35/celu_v2.h"

template <typename T>
__global__ __aicore__ void RunCeluV2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* tilingData = reinterpret_cast<const CeluV2TilingData*>(tiling);
    NsCeluV2::CeluV2<T> op;
    op.Init(x, y, tilingData);
    op.Process();
}

namespace {

constexpr size_t GUARD_BYTES = 32;
constexpr uint8_t GUARD_VALUE = 0xA5;

struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(ptr);
        }
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

class CeluV2KernelTest : public testing::Test {
protected:
    static void TearDownTestCase() { kernel_ut::CleanGeneratedBinFiles("./celu_v2_data"); }
};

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
    ASSERT_EQ(actual.size(), golden.size());
    const float tolerance = std::is_same_v<T, float> ? 1e-4f : (std::is_same_v<T, bfloat16_t> ? 4e-3f : 1e-3f);
    for (size_t i = 0; i < actual.size(); ++i) {
        const float actualValue = ToFloat(actual[i]);
        const float goldenValue = ToFloat(golden[i]);
        if (std::isnan(goldenValue)) {
            EXPECT_TRUE(std::isnan(actualValue)) << "index=" << i;
        } else if (std::isinf(goldenValue)) {
            EXPECT_EQ(actualValue, goldenValue) << "index=" << i;
        } else {
            EXPECT_NEAR(actualValue, goldenValue, tolerance + tolerance * std::fabs(goldenValue)) << "index=" << i;
        }
    }
}

template <typename T>
void RunCase(const std::string& name, const std::string& dtype, int64_t count, float alpha, uint32_t blockDim,
             int64_t tileLength)
{
    ASSERT_GT(count, 0);
    ASSERT_GT(blockDim, 0U);
    ASSERT_GT(tileLength, 0);
    kernel_ut::SetupTestEnvironment("activation/celu_v2/tests/ut/op_kernel/celu_v2_data", "celu_v2_data");
    ASSERT_TRUE(kernel_ut::RunGenData("./celu_v2_data", {name, dtype, std::to_string(count), std::to_string(alpha)}));
    const std::string path = kernel_ut::GetTestWorkDir() + "/celu_v2_data/";
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    GmBuffer xBase(static_cast<uint8_t*>(AscendC::GmAlloc(bytes + 2 * GUARD_BYTES)));
    GmBuffer yBase(static_cast<uint8_t*>(AscendC::GmAlloc(bytes + 2 * GUARD_BYTES)));
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CeluV2TilingData))));
    ASSERT_NE(xBase, nullptr);
    ASSERT_NE(yBase, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memset(xBase.get(), GUARD_VALUE, bytes + 2 * GUARD_BYTES);
    std::memset(yBase.get(), GUARD_VALUE, bytes + 2 * GUARD_BYTES);
    uint8_t* x = xBase.get() + GUARD_BYTES;
    uint8_t* y = yBase.get() + GUARD_BYTES;
    size_t inputFileSize = bytes;
    ASSERT_TRUE(ReadFile(path + name + "_input.bin", inputFileSize, x, bytes));
    ASSERT_EQ(inputFileSize, bytes);

    auto* tilingData = reinterpret_cast<CeluV2TilingData*>(tiling.get());
    std::memset(tilingData, 0, sizeof(*tilingData));
    tilingData->totalNum = count;
    tilingData->blockFactor = count / blockDim;
    tilingData->blockRemainder = count % blockDim;
    tilingData->tileDataNum = tileLength;
    tilingData->alpha = alpha;

    auto kernel = [](GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR ws, GM_ADDR td) { RunCeluV2<T>(xAddr, yAddr, ws, td); };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, x, y, workspace.get(), tiling.get());

    for (size_t i = 0; i < GUARD_BYTES; ++i) {
        EXPECT_EQ(yBase.get()[i], GUARD_VALUE) << "leading guard index=" << i;
        EXPECT_EQ(yBase.get()[GUARD_BYTES + bytes + i], GUARD_VALUE) << "trailing guard index=" << i;
    }
    std::vector<T> actual(static_cast<size_t>(count));
    std::memcpy(actual.data(), y, bytes);
    std::vector<T> golden(static_cast<size_t>(count));
    size_t goldenFileSize = bytes;
    ASSERT_TRUE(ReadFile(path + name + "_golden.bin", goldenFileSize, golden.data(), bytes));
    ASSERT_EQ(goldenFileSize, bytes);
    AssertGolden(actual, golden);
}

TEST_F(CeluV2KernelTest, Fp32NonAlignedTailAndMulticore)
{
    RunCase<float>("fp32_tail_multicore", "float32", 16403, 1.0f, 4, 4096);
}

TEST_F(CeluV2KernelTest, Fp16LargeAlphaExercisesInnerGuard)
{
    RunCase<half>("fp16_inner_guard", "float16", 129, 1000.0f, 1, 64);
}

TEST_F(CeluV2KernelTest, Bf16SmallAlphaExercisesOuterGuard)
{
    RunCase<bfloat16_t>("bf16_outer_guard", "bfloat16", 131, 0.001f, 1, 64);
}

TEST_F(CeluV2KernelTest, Fp32NegativeAlpha) { RunCase<float>("fp32_negative_alpha", "float32", 67, -1.0f, 1, 64); }

TEST_F(CeluV2KernelTest, Fp32SpecialValuesAndSignedZero) { RunCase<float>("fp32_special", "float32", 73, 1.0f, 1, 64); }

} // namespace
