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
#include <cmath>
#include <cstdint>
#include <memory>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../test_add_rms_norm_cast_regbase.h"
#include "add_rms_norm_cast_apt.cpp"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 310
#error "Recompute tests must execute the Ascend 950 kernel branch"
#endif

namespace {
struct RecomputeGmDeleter {
    void operator()(uint8_t* pointer) const { AscendC::GmFree(pointer); }
};
using RecomputeGmBuffer = std::unique_ptr<uint8_t, RecomputeGmDeleter>;
RecomputeGmBuffer RecomputeAllocate(size_t bytes)
{
    return RecomputeGmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
}

class ADD_RMS_RECOMPUTE_SUITE : public testing::TestWithParam<uint64_t> {};

TEST_P(ADD_RMS_RECOMPUTE_SUITE, matches_all_outputs_and_preserves_guards_and_workspace)
{
    // Multiple rows per core and an incomplete last core. Shapes exercise both tail-fold branches.
    using Input = DTYPE_X1;
    constexpr uint64_t ROWS = 5;
    constexpr uint32_t CORES = 2;
    constexpr uint64_t TILE = 8192;
    constexpr size_t GUARD = 16;
    constexpr float SENTINEL = 123.0f;
    const uint64_t n = GetParam();
    const size_t elements = ROWS * n;
    auto x1 = RecomputeAllocate(elements * sizeof(Input));
    auto x2 = RecomputeAllocate(elements * sizeof(Input));
    auto gamma = RecomputeAllocate(n * sizeof(Input));
    auto x = RecomputeAllocate((elements + 2 * GUARD) * sizeof(Input));
    auto y1 = RecomputeAllocate((elements + 2 * GUARD) * sizeof(float));
    auto y2 = RecomputeAllocate((elements + 2 * GUARD) * sizeof(Input));
    auto rstd = RecomputeAllocate((ROWS + 2 * GUARD) * sizeof(float));
    auto workspace = RecomputeAllocate(4096);
    auto tiling = RecomputeAllocate(sizeof(AddRmsNormCastRegbaseTilingData));
    auto* a = reinterpret_cast<Input*>(x1.get());
    auto* b = reinterpret_cast<Input*>(x2.get());
    auto* g = reinterpret_cast<Input*>(gamma.get());
    auto* outX = reinterpret_cast<Input*>(x.get());
    auto* outY1 = reinterpret_cast<float*>(y1.get());
    auto* outY2 = reinterpret_cast<Input*>(y2.get());
    auto* outRstd = reinterpret_cast<float*>(rstd.get());
    for (size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<Input>((static_cast<int>(i % 31) - 15) * 0.125f);
        b[i] = static_cast<Input>((static_cast<int>(i % 19) - 9) * 0.0625f);
    }
    for (size_t j = 0; j < n; ++j) {
        g[j] = static_cast<Input>(0.5f + (j % 7) * 0.125f);
    }
    std::fill_n(outX, elements + 2 * GUARD, static_cast<Input>(SENTINEL));
    std::fill_n(outY1, elements + 2 * GUARD, SENTINEL);
    std::fill_n(outY2, elements + 2 * GUARD, static_cast<Input>(SENTINEL));
    std::fill_n(outRstd, ROWS + 2 * GUARD, SENTINEL);
    std::fill_n(workspace.get(), 4096, uint8_t{0xA5});
    auto* data = reinterpret_cast<AddRmsNormCastRegbaseTilingData*>(tiling.get());
    *data = {};
    data->numM = ROWS;
    data->numN = n;
    data->baseM = 1;
    data->baseN = TILE;
    data->baseNDtypeAlign = TILE;
    data->baseNReduceAlign = TILE;
    data->powerSplit = TILE;
    data->powerLoop = 1;
    while (data->powerLoop * 2 * TILE <= n) {
        data->powerLoop *= 2;
    }
    data->mPerCore = 3;
    data->mLastCore = 2;
    data->epsilon = 1e-6f;
    data->avgFactor = 1.0f / n;
    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_rms_norm_cast, CORES, x1.get(), x2.get(), gamma.get(), reinterpret_cast<uint8_t*>(outY1 + GUARD),
                reinterpret_cast<uint8_t*>(outY2 + GUARD), reinterpret_cast<uint8_t*>(outRstd + GUARD),
                reinterpret_cast<uint8_t*>(outX + GUARD), workspace.get(), tiling.get());
    for (size_t row = 0; row < ROWS; ++row) {
        double squares = 0;
        for (size_t j = 0; j < n; ++j) {
            const size_t k = row * n + j;
            const float sum = static_cast<float>(a[k]) + static_cast<float>(b[k]);
            squares += static_cast<double>(sum) * sum;
        }
        const float expectedRstd = 1.0 / std::sqrt(squares / n + data->epsilon);
        ASSERT_NEAR(outRstd[GUARD + row], expectedRstd, 1e-5f);
        for (size_t j = 0; j < n; ++j) {
            const size_t k = row * n + j;
            const float sum = static_cast<float>(a[k]) + static_cast<float>(b[k]);
            const float expectedY = (sum * expectedRstd) * static_cast<float>(g[j]);
            ASSERT_EQ(static_cast<float>(outX[GUARD + k]), static_cast<float>(static_cast<Input>(sum)));
            ASSERT_NEAR(outY1[GUARD + k], expectedY, 1e-4f + std::abs(expectedY) * 1e-4f);
            ASSERT_NEAR(static_cast<float>(outY2[GUARD + k]), expectedY, 0.001f + std::abs(expectedY) * 0.008f);
        }
    }
    for (size_t i = 0; i < GUARD; ++i) {
        ASSERT_EQ(static_cast<float>(outX[i]), SENTINEL);
        ASSERT_EQ(static_cast<float>(outX[GUARD + elements + i]), SENTINEL);
        ASSERT_EQ(outY1[i], SENTINEL);
        ASSERT_EQ(outY1[GUARD + elements + i], SENTINEL);
        ASSERT_EQ(static_cast<float>(outY2[i]), SENTINEL);
        ASSERT_EQ(static_cast<float>(outY2[GUARD + elements + i]), SENTINEL);
        ASSERT_EQ(outRstd[i], SENTINEL);
        ASSERT_EQ(outRstd[GUARD + ROWS + i], SENTINEL);
    }
    for (size_t i = 0; i < 4096; ++i) {
        ASSERT_EQ(workspace.get()[i], uint8_t{0xA5});
    }
}

INSTANTIATE_TEST_SUITE_P(TailBoundaries, ADD_RMS_RECOMPUTE_SUITE,
                         testing::Values(8192ULL, 10000ULL, 12289ULL, 16000ULL, 16384ULL, 50001ULL));
} // namespace
