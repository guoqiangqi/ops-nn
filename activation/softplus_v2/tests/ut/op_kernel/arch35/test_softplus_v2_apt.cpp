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
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#define __SOFTPLUS_V2_TILING_KEY_H__
#include "../../../../op_kernel/arch35/softplus_v2.h"

template <typename T>
static void RunSoftplusV2(GM_ADDR x, GM_ADDR y, GM_ADDR, GM_ADDR tiling)
{
    const auto* tilingData = reinterpret_cast<const SoftplusV2TilingData*>(tiling);
    NsSoftplusV2::SoftplusV2<T> op;
    op.Init(x, y, tilingData);
    op.Process();
}

class SoftplusV2KernelTest : public testing::Test {};

TEST_F(SoftplusV2KernelTest, Fp32TailIsInitializedAndCopyOutWritesOnlyCurrentNum)
{
    constexpr int64_t dataNum = 65;
    constexpr int64_t allocationNum = 128;
    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(allocationNum * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(allocationNum * sizeof(float)));
    auto* tiling = reinterpret_cast<SoftplusV2TilingData*>(AscendC::GmAlloc(sizeof(SoftplusV2TilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);

    for (int64_t i = 0; i < allocationNum; ++i) {
        x[i] = static_cast<float>(i - 32) / 8.0f;
        y[i] = -12345.0f;
    }
    *tiling = {dataNum, dataNum, allocationNum, 1.0f, 20.0f, 1.0f};
    auto kernel = [](GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tilingData) {
        RunSoftplusV2<float>(input, output, workspace, tilingData);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(kernel, 1, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(y), nullptr,
                reinterpret_cast<GM_ADDR>(tiling));

    for (int64_t i = 0; i < dataNum; ++i) {
        const float golden = std::log1p(std::exp(x[i]));
        EXPECT_NEAR(y[i], golden, 1.0e-5f) << "index=" << i;
    }
    for (int64_t i = dataNum; i < allocationNum; ++i) {
        EXPECT_FLOAT_EQ(y[i], -12345.0f) << "index=" << i;
    }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}

TEST_F(SoftplusV2KernelTest, PositiveZeroBetaShortCircuitsAllFp32Inputs)
{
    const std::vector<float> values = {0.0f, 1.0f, -1.0f, std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity(),
                                       std::numeric_limits<float>::quiet_NaN()};
    const int64_t dataNum = static_cast<int64_t>(values.size());
    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(dataNum * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(dataNum * sizeof(float)));
    auto* tiling = reinterpret_cast<SoftplusV2TilingData*>(AscendC::GmAlloc(sizeof(SoftplusV2TilingData)));
    for (int64_t i = 0; i < dataNum; ++i) {
        x[i] = values[static_cast<size_t>(i)];
    }
    *tiling = {dataNum, dataNum, 64, 0.0f, 20.0f, std::numeric_limits<float>::infinity()};
    auto kernel = [](GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tilingData) {
        RunSoftplusV2<float>(input, output, workspace, tilingData);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(kernel, 1, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(y), nullptr,
                reinterpret_cast<GM_ADDR>(tiling));
    for (int64_t i = 0; i < dataNum; ++i) {
        EXPECT_TRUE(std::isinf(y[i]));
        EXPECT_FALSE(std::signbit(y[i]));
    }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}

TEST_F(SoftplusV2KernelTest, NegativeZeroBetaShortCircuitsHalfPath)
{
    constexpr int64_t dataNum = 3;
    auto* x = reinterpret_cast<half*>(AscendC::GmAlloc(dataNum * sizeof(half)));
    auto* y = reinterpret_cast<half*>(AscendC::GmAlloc(dataNum * sizeof(half)));
    auto* tiling = reinterpret_cast<SoftplusV2TilingData*>(AscendC::GmAlloc(sizeof(SoftplusV2TilingData)));
    x[0] = static_cast<half>(0.0f);
    x[1] = static_cast<half>(std::numeric_limits<float>::infinity());
    x[2] = static_cast<half>(std::numeric_limits<float>::quiet_NaN());
    *tiling = {dataNum, dataNum, 64, -0.0f, 20.0f, -std::numeric_limits<float>::infinity()};
    auto kernel = [](GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tilingData) {
        RunSoftplusV2<half>(input, output, workspace, tilingData);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(kernel, 1, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(y), nullptr,
                reinterpret_cast<GM_ADDR>(tiling));
    for (int64_t i = 0; i < dataNum; ++i) {
        const float value = static_cast<float>(y[i]);
        EXPECT_TRUE(std::isinf(value));
        EXPECT_TRUE(std::signbit(value));
    }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}
