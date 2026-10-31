/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstring>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../../op_kernel/celu.cpp"

TEST(celu_test, positive_branch_scales_input)
{
    constexpr size_t kElementCount = 4;
    constexpr size_t kBufferSize = kElementCount * sizeof(float);
    const std::array<float, kElementCount> input{-1.0f, 0.0f, 1.0f, 2.0f};
    const std::array<float, kElementCount> expected{std::exp(-0.5f) - 1.0f, 0.0f, 2.0f, 4.0f};

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CeluTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(x, input.data(), kBufferSize);

    auto* tilingData = reinterpret_cast<CeluTilingData*>(tiling);
    tilingData->totalNum = kElementCount;
    tilingData->blockFactor = kElementCount;
    tilingData->ubFactor = 256;
    tilingData->alpha1 = 1.0f;
    tilingData->alpha2 = 2.0f;
    tilingData->alpha3 = 2.0f;

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::celu<float>(x, y, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, nullptr, tiling);

    const auto* output = reinterpret_cast<const float*>(y);
    for (size_t i = 0; i < kElementCount; ++i) {
        EXPECT_NEAR(output[i], expected[i], 1e-4f) << "element " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}

TEST(celu_test, positive_branch_boundary_around_zero)
{
    constexpr size_t kElementCount = 4;
    constexpr size_t kBufferSize = kElementCount * sizeof(float);
    const float epsilon = 1e-4f;
    const std::array<float, kElementCount> input{-epsilon, -0.0f, 0.0f, epsilon};
    const std::array<float, kElementCount> expected{
        std::exp(-epsilon / 2.0f) - 1.0f, 0.0f, 0.0f, 2.0f * epsilon};

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CeluTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(x, input.data(), kBufferSize);

    auto* tilingData = reinterpret_cast<CeluTilingData*>(tiling);
    tilingData->totalNum = kElementCount;
    tilingData->blockFactor = kElementCount;
    tilingData->ubFactor = 256;
    tilingData->alpha1 = 1.0f;
    tilingData->alpha2 = 2.0f;
    tilingData->alpha3 = 2.0f;

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::celu<float>(x, y, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, nullptr, tiling);

    const auto* output = reinterpret_cast<const float*>(y);
    for (size_t i = 0; i < kElementCount; ++i) {
        EXPECT_NEAR(output[i], expected[i], 2e-6f) << "element " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}

TEST(celu_test, fp16_repeated_ub_loop_and_tail)
{
    constexpr size_t kElementCount = 300;
    constexpr size_t kUbFactor = 256;
    constexpr size_t kBufferSize = kElementCount * sizeof(AscendC::half);
    constexpr float kAlpha3 = 1.3f;
    std::array<AscendC::half, kElementCount> input;
    for (size_t i = 0; i < kElementCount; ++i) {
        input[i] = static_cast<AscendC::half>(static_cast<int>(i % 4) - 1);
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(kBufferSize));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CeluTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(x, input.data(), kBufferSize);

    auto* tilingData = reinterpret_cast<CeluTilingData*>(tiling);
    tilingData->totalNum = kElementCount;
    tilingData->blockFactor = kElementCount;
    tilingData->ubFactor = kUbFactor;
    tilingData->alpha1 = 1.0f;
    tilingData->alpha2 = 2.0f;
    tilingData->alpha3 = kAlpha3;

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::celu<AscendC::half>(x, y, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, nullptr, tiling);

    const auto* output = reinterpret_cast<const AscendC::half*>(y);
    const float roundedAlpha3 = static_cast<float>(static_cast<AscendC::half>(kAlpha3));
    for (size_t i = 0; i < kElementCount; ++i) {
        const float value = static_cast<float>(input[i]);
        const float expected = value >= 0.0f ? roundedAlpha3 * value : std::exp(value / 2.0f) - 1.0f;
        EXPECT_NEAR(static_cast<float>(output[i]), expected, 2e-3f) << "element " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
}
