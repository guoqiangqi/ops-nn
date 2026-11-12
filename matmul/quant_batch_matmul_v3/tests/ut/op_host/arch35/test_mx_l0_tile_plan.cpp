/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
class MxTiling : public optiling::AdaptiveSlidingWindowMXBasicAPITiling {
public:
    explicit MxTiling(ge::DataType dtype = ge::DT_FLOAT8_E4M3FN) : AdaptiveSlidingWindowMXBasicAPITiling(nullptr)
    {
        inputParams_.Reset();
        inputParams_.aDtype = inputParams_.bDtype = dtype;
    }
};
constexpr uint64_t L0_AB_BYTES = 65536;
constexpr uint64_t L0_C_BYTES = 262144;
} // namespace

TEST(MxL0TilePlan, SelectsMOrNAndPreservesFallback)
{
    MxTiling tiling;
    const auto choose = [&tiling](uint64_t m, uint64_t n, uint64_t k) {
        return tiling.SelectMxL0TilePlan(m, n, k, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, true);
    };
    auto plan = choose(128, 128, 256);
    EXPECT_EQ(plan.mL0, 128U);
    EXPECT_EQ(plan.nL0, 128U);
    EXPECT_EQ(plan.baseK, 128U);
    plan = choose(256, 256, 256);
    EXPECT_EQ(plan.mL0, 256U);
    EXPECT_EQ(plan.nL0, 128U);
    EXPECT_EQ(plan.baseK, 128U);
    plan = choose(256, 144, 256);
    EXPECT_EQ(plan.mL0, 128U);
    EXPECT_EQ(plan.nL0, 144U);
    EXPECT_EQ(plan.baseK, 128U);
    EXPECT_EQ(choose(256, 256, 64).baseK, 64U);
    EXPECT_EQ(choose(0, 128, 256).mL0, 0U);
    EXPECT_EQ(choose(512, 512, 256).mL0, 0U);
    EXPECT_EQ(choose(256, 256, 63).mL0, 0U);
    EXPECT_EQ(tiling.SelectMxL0TilePlan(256, 256, 256, 1024, 1024, L0_C_BYTES, false, true).mL0, 0U);
}

TEST(MxL0TilePlan, UsesFp4CapacityAndTransposeAlignment)
{
    MxTiling fp8;
    const auto fp8Plan = fp8.SelectMxL0TilePlan(256, 256, 512, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, true);
    EXPECT_EQ(fp8Plan.baseK, 128U);
    EXPECT_NE(fp8.SelectMxL0TilePlan(32, 128, 256, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, true, true).mL0, 0U);
    EXPECT_NE(fp8.SelectMxL0TilePlan(128, 32, 256, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, false).mL0, 0U);
    MxTiling fp4(ge::DT_FLOAT4_E2M1);
    const auto fp4Plan = fp4.SelectMxL0TilePlan(256, 256, 512, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, true);
    EXPECT_EQ(fp4Plan.baseK, 256U);
    EXPECT_EQ(fp4Plan.mL0, 256U);
    EXPECT_EQ(fp4Plan.nL0, 128U);
    const auto splitM = fp4.SelectMxL0TilePlan(256, 144, 512, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, true);
    EXPECT_EQ(splitM.mL0, 128U);
    EXPECT_EQ(splitM.nL0, 144U);
    EXPECT_EQ(fp4.SelectMxL0TilePlan(32, 128, 256, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, true, true).mL0, 0U);
    EXPECT_EQ(fp4.SelectMxL0TilePlan(128, 32, 256, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, false, false).mL0, 0U);
}

TEST(MxL0TilePlan, RespectsResourcesAndAlignment)
{
    uint32_t selectedCount = 0;
    uint32_t splitMCount = 0;
    uint32_t splitNCount = 0;
    const bool transposePairs[][2] = {{false, false}, {false, true}, {true, false}, {true, true}};
    for (auto dtype : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT4_E2M1}) {
        MxTiling tiling(dtype);
        const uint64_t elementsPerByte = dtype == ge::DT_FLOAT4_E2M1 ? 2UL : 1UL;
        for (const auto& transpose : transposePairs) {
            for (uint64_t m = 16; m <= 512; m += 16) {
                for (uint64_t n = 16; n <= 512; n += 16) {
                    for (uint64_t k : {64UL, 128UL, 192UL, 256UL, 384UL, 512UL, 768UL, 1024UL}) {
                        const auto plan = tiling.SelectMxL0TilePlan(
                            m, n, k, L0_AB_BYTES, L0_AB_BYTES, L0_C_BYTES, transpose[0], transpose[1]);
                        if (plan.mL0 == 0) {
                            EXPECT_EQ(plan.nL0, 0U);
                            EXPECT_EQ(plan.baseK, 0U);
                            continue;
                        }
                        ASSERT_NE(plan.nL0, 0U);
                        ASSERT_NE(plan.baseK, 0U);
                        ++selectedCount;
                        splitMCount += plan.mL0 < m;
                        splitNCount += plan.nL0 < n;
                        EXPECT_EQ(m % plan.mL0, 0UL);
                        EXPECT_EQ(n % plan.nL0, 0UL);
                        EXPECT_EQ(k % plan.baseK, 0UL);
                        EXPECT_LE((m / plan.mL0) * (n / plan.nL0), 2UL);
                        EXPECT_LE(plan.mL0 * plan.nL0 * sizeof(float), L0_C_BYTES / 2);
                        EXPECT_LE(plan.mL0 * plan.baseK / elementsPerByte, L0_AB_BYTES / 2);
                        EXPECT_LE(plan.nL0 * plan.baseK / elementsPerByte, L0_AB_BYTES / 2);
                        EXPECT_EQ(plan.mL0 % (transpose[0] ? 32 * elementsPerByte : 16), 0U);
                        EXPECT_EQ(plan.nL0 % (transpose[1] ? 16 : 32 * elementsPerByte), 0U);
                        EXPECT_EQ(plan.baseK % 64, 0U);
                    }
                }
            }
        }
    }
    EXPECT_GT(selectedCount, 0U);
    EXPECT_GT(splitMCount, 0U);
    EXPECT_GT(splitNCount, 0U);
}
