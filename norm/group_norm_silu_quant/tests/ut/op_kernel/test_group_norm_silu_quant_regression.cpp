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
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "group_norm_silu_quant_tiling_def.h"

extern "C" __global__ __aicore__ void group_norm_silu_quant(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR quantScale, GM_ADDR silu, GM_ADDR mean,
    GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling);

namespace {
constexpr size_t GUARD_SIZE = 32;
constexpr uint8_t GUARD_VALUE = 0x5a;

class GuardedBuffer {
public:
    explicit GuardedBuffer(size_t size) : size_(size)
    {
        allocation_ = static_cast<uint8_t*>(AscendC::GmAlloc(size + 2 * GUARD_SIZE));
        std::memset(allocation_, GUARD_VALUE, size + 2 * GUARD_SIZE);
    }

    ~GuardedBuffer() { AscendC::GmFree(allocation_); }
    GuardedBuffer(const GuardedBuffer&) = delete;
    GuardedBuffer& operator=(const GuardedBuffer&) = delete;
    uint8_t* Data() { return allocation_ + GUARD_SIZE; }

    void CheckGuards() const
    {
        for (size_t i = 0; i < GUARD_SIZE; ++i) {
            EXPECT_EQ(allocation_[i], GUARD_VALUE);
            EXPECT_EQ(allocation_[GUARD_SIZE + size_ + i], GUARD_VALUE);
        }
    }

private:
    size_t size_;
    uint8_t* allocation_;
};

struct RegressionCase {
    int64_t batch;
    int64_t channels;
    int64_t hw;
    int64_t groups;
    float offset;
    float step;
    bool perChannel;
    float epsilon = 1e-5f;
};

class GroupNormSiluQuantRegression : public testing::TestWithParam<RegressionCase> {};

TEST_P(GroupNormSiluQuantRegression, StatisticsAndQuantizedOutputMatchCenteredReference)
{
    const auto testCase = GetParam();
    const int64_t count = testCase.batch * testCase.channels * testCase.hw;
    const int64_t groupCount = testCase.batch * testCase.groups;
    const int64_t groupSize = testCase.channels / testCase.groups * testCase.hw;
    const int64_t scaleCount = testCase.perChannel ? testCase.channels : 1;
    GuardedBuffer x(count * sizeof(half));
    GuardedBuffer gamma(testCase.channels * sizeof(half));
    GuardedBuffer beta(testCase.channels * sizeof(half));
    GuardedBuffer quantScale(scaleCount * sizeof(float));
    GuardedBuffer output(count);
    GuardedBuffer mean(groupCount * sizeof(half));
    GuardedBuffer rstd(groupCount * sizeof(half));
    GuardedBuffer workspace(4096 * 16);
    GuardedBuffer tiling(sizeof(GroupNormSiluQuantTilingData));
    auto* input = reinterpret_cast<half*>(x.Data());
    auto* weights = reinterpret_cast<half*>(gamma.Data());
    auto* biases = reinterpret_cast<half*>(beta.Data());
    auto* scales = reinterpret_cast<float*>(quantScale.Data());
    for (int64_t i = 0; i < count; ++i) {
        input[i] = static_cast<half>(testCase.offset + testCase.step * (i % 7));
    }
    for (int64_t c = 0; c < testCase.channels; ++c) {
        weights[c] = static_cast<half>(1.0f + 0.125f * (c % 3));
        biases[c] = static_cast<half>(0.25f);
    }
    for (int64_t c = 0; c < scaleCount; ++c) {
        scales[c] = 0.25f * (1 + c % 3);
    }

    auto* data = reinterpret_cast<GroupNormSiluQuantTilingData*>(tiling.Data());
    *data = {};
    data->numGroups = testCase.groups;
    data->hwNum = testCase.hw;
    data->elemNum = groupSize;
    data->shapeC = testCase.channels;
    data->shapeD = testCase.channels / testCase.groups;
    data->shapeQuantScale = scaleCount;
    data->realCoreNum = 1;
    data->numPerCore = groupCount;
    data->numLastCore = groupCount;
    data->processSize = 8192;
    data->loopNum = (groupSize + data->processSize - 1) / data->processSize;
    data->loopTail = groupSize - (data->loopNum - 1) * data->processSize;
    data->innerLoopNum = (testCase.hw + data->processSize - 1) / data->processSize;
    data->innerLoopTail = testCase.hw - (data->innerLoopNum - 1) * data->processSize;
    data->tilingKey = 1031;
    data->epsilon = testCase.epsilon;
    data->activateSilu = true;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(1031);
    ICPU_RUN_KF(group_norm_silu_quant, 1, x.Data(), gamma.Data(), beta.Data(), quantScale.Data(),
                output.Data(), mean.Data(), rstd.Data(), workspace.Data(), tiling.Data());

    const auto* actualMean = reinterpret_cast<const half*>(mean.Data());
    const auto* actualRstd = reinterpret_cast<const half*>(rstd.Data());
    const auto* actualOutput = reinterpret_cast<const int8_t*>(output.Data());
    for (int64_t group = 0; group < groupCount; ++group) {
        double referenceMean = 0.0;
        for (int64_t i = 0; i < groupSize; ++i) {
            referenceMean += static_cast<float>(input[group * groupSize + i]);
        }
        referenceMean /= groupSize;
        double variance = 0.0;
        for (int64_t i = 0; i < groupSize; ++i) {
            const double delta = static_cast<float>(input[group * groupSize + i]) - referenceMean;
            variance += delta * delta;
        }
        const double referenceRstd = 1.0 / std::sqrt(variance / groupSize + data->epsilon);
        EXPECT_TRUE(std::isfinite(static_cast<float>(actualMean[group])));
        EXPECT_TRUE(std::isfinite(static_cast<float>(actualRstd[group])));
        EXPECT_NEAR(static_cast<float>(actualMean[group]), referenceMean,
                    std::max(1e-3, std::abs(referenceMean) * 1e-3));
        EXPECT_NEAR(static_cast<float>(actualRstd[group]), referenceRstd, referenceRstd * 1e-3);
        for (int64_t i = 0; i < groupSize; ++i) {
            const int64_t index = group * groupSize + i;
            const int64_t channel = (index / testCase.hw) % testCase.channels;
            const double normalized = (static_cast<float>(input[index]) - referenceMean) * referenceRstd *
                                          static_cast<float>(weights[channel]) + static_cast<float>(biases[channel]);
            const double activated = normalized / (1.0 + std::exp(-normalized));
            const double quantized = std::nearbyint(activated / scales[testCase.perChannel ? channel : 0]);
            const int referenceOutput = static_cast<int>(std::max(-128.0, std::min(127.0, quantized)));
            EXPECT_LE(std::abs(static_cast<int>(actualOutput[index]) - referenceOutput), 1);
        }
    }
    output.CheckGuards();
    mean.CheckGuards();
    rstd.CheckGuards();
}

INSTANTIATE_TEST_SUITE_P(
    A2A3, GroupNormSiluQuantRegression,
    testing::Values(
        RegressionCase{1, 2, 8192, 2, 1023.0f, 0.0f, false},
        RegressionCase{1, 2, 16401, 2, 1023.0f, 0.0f, true},
        RegressionCase{2, 8, 16, 2, 1000.0f, 0.5f, false},
        RegressionCase{2, 16, 64, 1, 10000.0f, 8.0f, true},
        RegressionCase{1, 4, 4097, 1, 1000.0f, 0.5f, true},
        RegressionCase{28, 74, 1, 37, 0.0f, 0.5f, false},
        RegressionCase{2, 8, 1, 8, 1000.0f, 0.5f, true},
        RegressionCase{2, 8, 3, 1, 0.0f, 0.5f, true},
        RegressionCase{2, 8, 15, 1, 0.0f, 0.5f, false},
        RegressionCase{2, 8, 16, 1, 0.0f, 0.5f, true},
        RegressionCase{2, 8, 16401, 8, -1023.0f, 0.0f, false, 1e-8f},
        RegressionCase{2, 8, 8193, 8, -1024.0f, 0.0f, true, 1e-8f}));
} // namespace
