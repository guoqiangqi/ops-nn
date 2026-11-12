/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>

#define private public
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"
#undef private

namespace {
using MxTiling = optiling::AdaptiveSlidingWindowMXBasicAPITiling;
} // namespace

TEST(MxL1ThreeBufferPlan, ShrinksOnlyWhenOriginalWindowDoesNotFit)
{
    uint64_t window = 6144;
    EXPECT_TRUE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 256, 6144, window));
    EXPECT_EQ(window, 4096UL);
    window = 2048;
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 256, 6144, window));
    EXPECT_EQ(window, 2048UL);
    window = 4096;
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 256, 6144, window));
    EXPECT_EQ(window, 4096UL);
    window = 65536;
    EXPECT_TRUE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 128, 256, 256, 513, window));
    EXPECT_EQ(window, 768UL);
}

TEST(MxL1ThreeBufferPlan, PreservesWindowOnInvalidOrInsufficientCapacity)
{
    uint64_t window = 6144;
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 512, 7168, window));
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 0, 7168, window));
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 255, 7168, window));
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 0, 256, 256, 7168, window));
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(524288, 256, 256, 256, 0, window));
    EXPECT_EQ(window, 6144UL);
    // Capacity can hold fewer than four blocks, but the shrink policy must decline it.
    EXPECT_FALSE(MxTiling::TryShrinkMxThreeBufferScaleKL1(410000, 256, 256, 256, 7168, window));
    EXPECT_EQ(window, 6144UL);
}

TEST(MxL1ThreeBufferPlan, MatchesIndependentAddressEnumeration)
{
    for (uint64_t l1 : {262144UL, 524288UL}) {
        for (uint64_t m : {16UL, 72UL, 128UL, 256UL}) {
            for (uint64_t n : {16UL, 144UL, 256UL, 512UL}) {
                for (uint64_t kl1 : {64UL, 128UL, 256UL, 512UL, 1024UL}) {
                    for (uint64_t k : {1UL, 513UL, 1280UL, 7168UL, 32768UL}) {
                        for (uint64_t original : {256UL, 777UL, 1024UL, 4096UL, 6144UL, 65536UL}) {
                            // Enumerate actual buffer addresses instead of inverting the production formula.
                            const auto endAddress = [=](uint64_t window) {
                                uint64_t front = 0;
                                for (uint64_t bytes : {m * kl1, m * kl1, n * kl1, n * kl1,
                                     m * ((window + 63) / 64) * 2, n * ((window + 63) / 64) * 2}) {
                                    front += bytes;
                                }
                                return std::max(l1 / 2, front) + m * kl1 + n * kl1 +
                                    m * ((window + 63) / 64) * 2 + n * ((window + 63) / 64) * 2;
                            };
                            EXPECT_EQ(MxTiling::CalcMxThreeBufferL1Size(l1, m, n, kl1, original) <= l1,
                                      endAddress(original) <= l1);
                            const uint64_t q = (k + kl1 - 1) / kl1;
                            uint64_t expected = 0;
                            if (endAddress(original) > l1) {
                                for (uint64_t blocks = std::min(4UL, q);
                                     blocks <= q && blocks * kl1 < original; ++blocks) {
                                    if (endAddress(blocks * kl1) <= l1) {
                                        expected = blocks * kl1;
                                    }
                                }
                            }
                            uint64_t window = original;
                            const bool selected = MxTiling::TryShrinkMxThreeBufferScaleKL1(
                                l1, m, n, kl1, k, window);
                            EXPECT_EQ(selected, expected != 0) << l1 << "/" << m << "/" << n << "/" << kl1 << "/" << k;
                            EXPECT_EQ(window, expected != 0 ? expected : original);
                        }
                    }
                }
            }
        }
    }
}
