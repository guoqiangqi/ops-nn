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

TEST(MxL1ThreeBufferPlan, CoversShortKAndPreservesFallback)
{
    uint64_t window = 6144;
    EXPECT_TRUE(MxTiling::TryComputeMxThreeBufferScaleKL1(524288, 256, 256, 256, 6144, window));
    EXPECT_EQ(window, 4096UL);
    window = 777;
    EXPECT_TRUE(MxTiling::TryComputeMxThreeBufferScaleKL1(524288, 128, 256, 256, 513, window));
    EXPECT_EQ(window, 768UL);
    window = 777;
    EXPECT_FALSE(MxTiling::TryComputeMxThreeBufferScaleKL1(524288, 256, 256, 512, 7168, window));
    EXPECT_EQ(window, 777UL);
    EXPECT_FALSE(MxTiling::TryComputeMxThreeBufferScaleKL1(524288, 256, 256, 0, 7168, window));
    EXPECT_FALSE(MxTiling::TryComputeMxThreeBufferScaleKL1(524288, 256, 256, 255, 7168, window));
    EXPECT_EQ(window, 777UL);
}

TEST(MxL1ThreeBufferPlan, MatchesIndependentAddressEnumeration)
{
    // Enumerate feasible windows using actual layout end addresses, not the selector's inverse formula.
    for (uint64_t l1 : {262144UL, 524288UL}) {
        for (uint64_t m : {16UL, 72UL, 128UL, 256UL}) {
            for (uint64_t n : {16UL, 144UL, 256UL, 512UL}) {
                for (uint64_t kl1 : {64UL, 128UL, 256UL, 512UL, 1024UL}) {
                    for (uint64_t k : {1UL, 513UL, 1280UL, 7168UL, 32768UL}) {
                        const uint64_t q = (k + kl1 - 1) / kl1;
                        uint64_t expected = 0;
                        for (uint64_t blocks = std::min(4UL, q); blocks <= q; ++blocks) {
                            const uint64_t d = (m + n) * kl1;
                            const uint64_t s = (m + n) * (blocks * kl1 / 64) * 2;
                            if (std::max(l1 / 2, 2 * d + s) + d + s <= l1) {
                                expected = blocks * kl1;
                            }
                        }
                        uint64_t window = 777;
                        const bool selected = MxTiling::TryComputeMxThreeBufferScaleKL1(l1, m, n, kl1, k, window);
                        EXPECT_EQ(selected, expected != 0) << l1 << "/" << m << "/" << n << "/" << kl1 << "/" << k;
                        EXPECT_EQ(window, expected != 0 ? expected : 777UL);
                    }
                }
            }
        }
    }
}
