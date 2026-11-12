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

TEST(MxL1BufferPlan, MaximizesScaleWindowForFp8AndFp4)
{
    MxL1Probe tiling;
    MxL1Probe::MxL1Plan plan{};
    for (uint64_t original : {1024UL, 2048UL, 6144UL}) {
        EXPECT_TRUE(tiling.TryMakeMxL1Plan({256, original, 256, 256, false}, 3, plan));
        EXPECT_EQ(plan.scaleKL1, 4096UL);
    }
    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = ge::DT_FLOAT4_E2M1;
    EXPECT_TRUE(tiling.TryMakeMxL1Plan({256, 1024, 256, 256, false}, 4, plan));
    EXPECT_EQ(plan.scaleKL1, 6144UL);
    tiling.inputParams_.kSize = 513;
    EXPECT_TRUE(tiling.TryMakeMxL1Plan({256, 1024, 256, 256, false}, 4, plan));
    EXPECT_EQ(plan.scaleKL1, 768UL);
}

TEST(MxL1BufferPlan, RequiresMinimumWindowAndPreservesFailedOutput)
{
    MxL1Probe tiling;
    MxL1Probe::MxL1Plan plan{128, 512, 2};
    tiling.aicoreParams_.l1Size = 410000;
    EXPECT_FALSE(tiling.TryMakeMxL1Plan({256, 6144, 256, 256, false}, 3, plan));
    EXPECT_EQ(plan.scaleKL1, 512UL);
    tiling.aicoreParams_.l1Size = 524288;
    tiling.tensorApiEnabled = false;
    EXPECT_FALSE(tiling.TryMakeMxL1Plan({256, 6144, 256, 256, false}, 3, plan));
    EXPECT_EQ(plan.l1BufferNum, 2U);
}

TEST(MxL1BufferPlan, PreservesFourBufferPriorityAndTwoBufferFallback)
{
    MxL1Probe tiling;
    auto plan = tiling.SelectMxL1Plan({512, 6144, 128, 256, false}, 128, 6144);
    EXPECT_EQ(plan.l1BufferNum, 4U);
    EXPECT_EQ(plan.kL1, 256UL);
    plan = tiling.SelectMxL1Plan({256, 2048, 256, 256, false}, 128, 2048);
    EXPECT_EQ(plan.l1BufferNum, 3U);
    EXPECT_EQ(plan.scaleKL1, 4096UL);
    tiling.tensorApiEnabled = false;
    plan = tiling.SelectMxL1Plan({256, 2048, 256, 256, false}, 128, 2048);
    EXPECT_EQ(plan.l1BufferNum, 2U);
    EXPECT_EQ(plan.scaleKL1, 2048UL);
}

TEST(MxL1BufferPlan, MatchesEnumeratedCapacityIncludingBiasAndFullLoad)
{
    MxL1Probe tiling;
    for (auto dtype : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1}) {
        tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = dtype;
        const uint64_t divisor = dtype == ge::DT_FLOAT4_E2M1 ? 2 : 1;
        for (bool full : {false, true}) {
            for (bool bias : {false, true}) {
                tiling.inputParams_.hasBias = bias;
                tiling.inputParams_.biasDtype = ge::DT_FLOAT;
                for (uint64_t k : {512UL, 1280UL, 6144UL, 16384UL}) {
                    tiling.inputParams_.kSize = k;
                    for (uint64_t kl1 : {128UL, 256UL, 512UL}) {
                        for (uint32_t buffers : {3U, 4U}) {
                            const uint64_t m = 128, n = 256;
                            const uint64_t fixed = n * kl1 / divisor * buffers +
                                (full ? m * k / divisor + m * k / 32 : m * kl1 / divisor * buffers) +
                                (bias ? n * 4 * 2 : 0);
                            uint64_t expected = 0;
                            const uint64_t kBlocks = (k + kl1 - 1) / kl1;
                            for (uint64_t blocks = std::min(4UL, kBlocks); blocks <= kBlocks; ++blocks) {
                                const uint64_t scaleBytes = (full ? n : m + n) * blocks * kl1 / 32 * 2;
                                if (fixed + scaleBytes <= tiling.aicoreParams_.l1Size) {
                                    expected = blocks * kl1;
                                }
                            }
                            MxL1Probe::MxL1Plan plan{};
                            const bool ok = tiling.TryMakeMxL1Plan({kl1, 2048, m, n, full}, buffers, plan);
                            EXPECT_EQ(ok, expected != 0);
                            if (ok) {
                                EXPECT_EQ(plan.scaleKL1, expected);
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(MxL1BufferPlan, KeepsArch92TwoFourBufferBranchAndScaleWindow)
{
    MxL1Probe tiling;
    tiling.basicTiling_.stepKa = tiling.basicTiling_.stepKb = 2;
    tiling.tilingData_.matmulTiling.baseK = 128;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        tiling.compileInfo_.npuArch = arch;
        for (bool hif4 : {false, true}) {
            tiling.inputParams_.isHif4PerGroup = hif4;
            tiling.inputParams_.aDtype = tiling.inputParams_.bDtype =
                hif4 ? Ops::NN::DT_HIFLOAT4 : ge::DT_FLOAT8_E4M3FN;
            tiling.inputParams_.scaleDtype = tiling.inputParams_.perTokenScaleDtype =
                hif4 ? Ops::NN::DT_HIFLOAT4_SCALE : ge::DT_FLOAT8_E8M0;
            for (uint64_t size : {128UL, 512UL}) {
                tiling.tilingData_.matmulTiling.baseM = tiling.tilingData_.matmulTiling.baseN = size;
                tiling.tilingData_.matmulTiling.scaleKL1 = 6144;
                tiling.CalculateNBufferNum();
                EXPECT_EQ(tiling.tilingData_.matmulTiling.scaleKL1, 6144U);
                EXPECT_EQ(tiling.tilingData_.matmulTiling.nBufferNum, size == 128 ? 4U : 2U);
            }
        }
    }
}
