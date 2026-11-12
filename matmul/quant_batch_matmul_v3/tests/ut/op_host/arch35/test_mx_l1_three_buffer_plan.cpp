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
#include "common/inc/op_host/op_const_def_nn.h"

#define private public
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"
#undef private

namespace {
class MxL1Probe : public optiling::AdaptiveSlidingWindowMXBasicAPITiling {
public:
    MxL1Probe() : AdaptiveSlidingWindowMXBasicAPITiling(nullptr)
    {
        inputParams_.Reset();
        inputParams_.kSize = 6144;
        inputParams_.aDtype = inputParams_.bDtype = ge::DT_FLOAT8_E4M3FN;
        inputParams_.scaleDtype = inputParams_.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
        inputParams_.isMxPerGroup = true;
        inputParams_.batchC = 1;
        compileInfo_.npuArch = NpuArch::DAV_3510;
        inputParams_.transA = false;
        inputParams_.transB = true;
        aicoreParams_.l1Size = 524288;
    }
    bool IsTensorApiEnabled() const override { return tensorApiEnabled; }
    bool tensorApiEnabled = true;
    using AdaptiveSlidingWindowMXBasicAPITiling::inputParams_;
    using AdaptiveSlidingWindowMXBasicAPITiling::aicoreParams_;
    using AdaptiveSlidingWindowMXBasicAPITiling::compileInfo_;
    using AdaptiveSlidingWindowMXBasicAPITiling::basicTiling_;
    using AdaptiveSlidingWindowMXBasicAPITiling::tilingData_;
};
} // namespace

TEST(MxL1ThreeBufferPlan, PreservesFeasibleWindowsAndSupportsFp4)
{
    MxL1Probe tiling;
    for (uint64_t window : {2048UL, 4096UL}) {
        MxL1Probe::MxL1EstimateParams params{256, window, 256, 256, false};
        const auto plan = tiling.SelectMxL1Plan(params, 128, window);
        EXPECT_EQ(plan.l1BufferNum, 3U);
        EXPECT_EQ(plan.scaleKL1, window);
    }
    MxL1Probe::MxL1EstimateParams params{256, 6144, 256, 256, false};
    EXPECT_TRUE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    EXPECT_EQ(params.scaleKL1, 4096UL);
    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = ge::DT_FLOAT4_E2M1;
    params = {512, 6144, 256, 256, false};
    EXPECT_TRUE(tiling.CanShrinkMxThreeBufferScaleKL1(params));
    EXPECT_TRUE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    EXPECT_EQ(params.scaleKL1, 4096UL);
    params = {256, 6144, 256, 256, false};
    const auto plan = tiling.SelectMxL1Plan(params, 128, params.scaleKL1);
    EXPECT_EQ(plan.l1BufferNum, 4U);
    EXPECT_EQ(plan.scaleKL1, 6144UL);
    tiling.inputParams_.hasBias = true;
    EXPECT_FALSE(tiling.CanShrinkMxThreeBufferScaleKL1(params));
    tiling.inputParams_.hasBias = false;
    params.isAFullLoad = true;
    EXPECT_FALSE(tiling.CanShrinkMxThreeBufferScaleKL1(params));
}

TEST(MxL1ThreeBufferPlan, PreservesTensorApiEligibility)
{
    MxL1Probe tiling;
    const MxL1Probe::MxL1EstimateParams params{256, 6144, 256, 256, false};
    tiling.tensorApiEnabled = false;
    EXPECT_FALSE(tiling.CanShrinkMxThreeBufferScaleKL1(params));
    EXPECT_FALSE(tiling.CanFitL1BufferNum(params, 3));
    const auto plan = tiling.SelectMxL1Plan(params, 128, params.scaleKL1);
    EXPECT_EQ(plan.l1BufferNum, 2U);
    EXPECT_EQ(plan.scaleKL1, params.scaleKL1);
}

TEST(MxL1ThreeBufferPlan, KeepsOriginalFourBufferCandidates)
{
    MxL1Probe tiling;
    tiling.inputParams_.kSize = 8192;
    auto plan = tiling.SelectMxL1Plan({512, 8192, 80, 160, false}, 128, 8192);
    EXPECT_EQ(plan.l1BufferNum, 4U);
    EXPECT_EQ(plan.kL1, 256UL);
    EXPECT_EQ(plan.scaleKL1, 8192UL);
    tiling.inputParams_.kSize = 5120;
    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = ge::DT_FLOAT4_E2M1;
    plan = tiling.SelectMxL1Plan({1024, 5120, 80, 144, false}, 256, 5120);
    EXPECT_EQ(plan.l1BufferNum, 4U);
    EXPECT_EQ(plan.kL1, 512UL);
    EXPECT_EQ(plan.scaleKL1, 5120UL);
}

TEST(MxL1ThreeBufferPlan, PreservesWindowOnFailure)
{
    MxL1Probe tiling;
    MxL1Probe::MxL1EstimateParams params{256, 6144, 256, 256, false};
    tiling.aicoreParams_.l1Size = 410000;
    EXPECT_FALSE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    EXPECT_EQ(params.scaleKL1, 6144UL);
    params.kL1 = 0;
    EXPECT_FALSE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    params.kL1 = 255;
    EXPECT_FALSE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    params.kL1 = 256;
    tiling.inputParams_.kSize = 0;
    EXPECT_FALSE(tiling.TryShrinkMxThreeBufferScaleKL1(params));
    EXPECT_EQ(params.scaleKL1, 6144UL);
}

TEST(MxL1ThreeBufferPlan, MatchesFp8AndFp4BufferAddressEnumeration)
{
    MxL1Probe tiling;
    for (auto dtype : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1}) {
        tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = dtype;
        const uint64_t divisor = dtype == ge::DT_FLOAT4_E2M1 ? 2 : 1;
        for (uint64_t l1 : {262144UL, 524288UL}) {
            tiling.aicoreParams_.l1Size = l1;
            for (uint64_t m : {16UL, 72UL, 128UL, 256UL}) {
                for (uint64_t n : {16UL, 144UL, 256UL, 512UL}) {
                    for (uint64_t kL1 : {64UL, 128UL, 256UL, 512UL, 1024UL}) {
                        for (uint64_t k : {1UL, 513UL, 1280UL, 7168UL, 32768UL}) {
                            tiling.inputParams_.kSize = k;
                            for (uint64_t original : {256UL, 1024UL, 4096UL, 6144UL, 65536UL}) {
                                const auto endAddress = [=](uint64_t window) {
                                    const uint64_t a = m * kL1 / divisor;
                                    const uint64_t b = n * kL1 / divisor;
                                    const uint64_t sa = m * ((window + 63) / 64) * 2;
                                    const uint64_t sb = n * ((window + 63) / 64) * 2;
                                    return std::max(l1 / 2, 2 * a + 2 * b + sa + sb) + a + b + sa + sb;
                                };
                                if (endAddress(original) <= l1) {
                                    continue; // The caller keeps fitting windows without invoking the shrink helper.
                                }
                                const uint64_t q = (k + kL1 - 1) / kL1;
                                uint64_t expected = 0;
                                for (uint64_t blocks = std::min(4UL, q);
                                     blocks <= q && blocks * kL1 < original; ++blocks) {
                                    if (endAddress(blocks * kL1) <= l1) {
                                        expected = blocks * kL1;
                                    }
                                }
                                MxL1Probe::MxL1EstimateParams params{kL1, original, m, n, false};
                                const bool ok = tiling.TryShrinkMxThreeBufferScaleKL1(params);
                                EXPECT_EQ(ok, expected != 0);
                                EXPECT_EQ(params.scaleKL1, expected != 0 ? expected : original);
                            }
                        }
                    }
                }
            }
        }
    }
}
