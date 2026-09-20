/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../../op_kernel/arch35/softsign_grad.h"

template <typename T, int BUFFER_MODE>
__global__ __aicore__ void RunSoftsignGrad(GM_ADDR gradients, GM_ADDR features, GM_ADDR output, GM_ADDR workspace,
                                           GM_ADDR tiling)
{
    const auto* tilingData = reinterpret_cast<const SoftsignGradTilingData*>(tiling);
    NsSoftsignGrad::SoftsignGrad<T, BUFFER_MODE> op;
    op.Init(gradients, features, output, tilingData);
    op.Process();
}

namespace {

struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(ptr);
        }
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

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
T FromFloat(float value)
{
    return static_cast<T>(value);
}

template <>
bfloat16_t FromFloat<bfloat16_t>(float value)
{
    uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    const uint32_t roundingBias = 0x7FFFU + ((raw >> 16) & 1U);
    const uint16_t bf16Raw = static_cast<uint16_t>((raw + roundingBias) >> 16);
    bfloat16_t result;
    std::memcpy(&result, &bf16Raw, sizeof(result));
    return result;
}

template <typename T>
void AssertGolden(const std::vector<T>& actual, const std::vector<T>& gradients, const std::vector<T>& features)
{
    ASSERT_EQ(actual.size(), gradients.size());
    const float rtol = std::is_same_v<T, float> ? 9.77e-4f :
                       (std::is_same_v<T, half> ? 1.95e-3f : 1.56e-2f);
    const float atol = std::is_same_v<T, float> ? 1.53e-5f :
                       (std::is_same_v<T, half> ? 1.95e-3f : 1.56e-2f);
    for (size_t i = 0; i < actual.size(); ++i) {
        const float gradient = ToFloat(gradients[i]);
        const float feature = ToFloat(features[i]);
        const float denominator = (1.0f + std::fabs(feature)) * (1.0f + std::fabs(feature));
        const float golden = ToFloat(FromFloat<T>(gradient / denominator));
        const float output = ToFloat(actual[i]);
        if (std::isnan(golden)) {
            uint16_t actualBits = 0;
            uint16_t gradientBits = 0;
            uint16_t featureBits = 0;
            std::memcpy(&actualBits, &actual[i], sizeof(actualBits));
            std::memcpy(&gradientBits, &gradients[i], sizeof(gradientBits));
            std::memcpy(&featureBits, &features[i], sizeof(featureBits));
            EXPECT_TRUE(std::isnan(output)) << "index=" << i << " output=" << output << " actual_bits=0x"
                                            << std::hex << actualBits << " gradient_bits=0x" << gradientBits
                                            << " feature_bits=0x" << featureBits;
        } else if (std::isinf(golden)) {
            EXPECT_EQ(output, golden) << "index=" << i;
        } else {
            EXPECT_NEAR(output, golden, atol + rtol * std::fabs(golden)) << "index=" << i;
        }
    }
}

template <typename T, int BUFFER_MODE>
void RunCase(size_t count, int64_t tileLength)
{
    ASSERT_GT(count, 0U);
    std::vector<T> gradients(count);
    std::vector<T> features(count);
    const float gradientPattern[] = {1.0f, -2.0f, 0.0f, 17.0f, -0.25f, 60000.0f};
    const float featurePattern[] = {0.0f, -0.0f, 1.0f, -3.0f, 60000.0f, -60000.0f, 0.25f};
    for (size_t i = 0; i < count; ++i) {
        gradients[i] = FromFloat<T>(gradientPattern[i % 6]);
        features[i] = FromFloat<T>(featurePattern[i % 7]);
    }
    if constexpr (!std::is_same_v<T, bfloat16_t>) {
        gradients[0] = FromFloat<T>(std::numeric_limits<float>::quiet_NaN());
        features[1] = FromFloat<T>(std::numeric_limits<float>::quiet_NaN());
    }
    features[2] = FromFloat<T>(std::numeric_limits<float>::infinity());
    features[3] = FromFloat<T>(-std::numeric_limits<float>::infinity());

    const size_t bytes = count * sizeof(T);
    GmBuffer gradientsGm(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    GmBuffer featuresGm(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    GmBuffer outputGm(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SoftsignGradTilingData))));
    ASSERT_NE(gradientsGm, nullptr);
    ASSERT_NE(featuresGm, nullptr);
    ASSERT_NE(outputGm, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(gradientsGm.get(), gradients.data(), bytes);
    std::memcpy(featuresGm.get(), features.data(), bytes);
    std::memset(outputGm.get(), 0xA5, bytes);
    auto* tilingData = reinterpret_cast<SoftsignGradTilingData*>(tiling.get());
    tilingData->totalNum = static_cast<int64_t>(count);
    tilingData->blockFactor = static_cast<int64_t>((count + 1) / 2);
    tilingData->ubFactor = tileLength;

    auto kernel = [](GM_ADDR gradientsAddr, GM_ADDR featuresAddr, GM_ADDR outputAddr, GM_ADDR ws, GM_ADDR td) {
        RunSoftsignGrad<T, BUFFER_MODE>(gradientsAddr, featuresAddr, outputAddr, ws, td);
    };
    ICPU_SET_TILING_KEY(BUFFER_MODE);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 2, gradientsGm.get(), featuresGm.get(), outputGm.get(), workspace.get(), tiling.get());

    std::vector<T> actual(count);
    std::memcpy(actual.data(), outputGm.get(), bytes);
    AssertGolden(actual, gradients, features);
}

TEST(SoftsignGradKernelTest, Fp32SingleBufferSpecialAndTail)
{
    RunCase<float, 0>(131, 64);
}

TEST(SoftsignGradKernelTest, Fp32DoubleBufferSpecialAndTail)
{
    RunCase<float, 1>(1031, 256);
}

TEST(SoftsignGradKernelTest, Fp16SingleBufferSpecialAndTail)
{
    RunCase<half, 0>(131, 64);
}

TEST(SoftsignGradKernelTest, Fp16DoubleBufferSpecialAndTail)
{
    RunCase<half, 1>(1031, 256);
}

TEST(SoftsignGradKernelTest, Bf16SingleBufferSpecialAndTail)
{
    RunCase<bfloat16_t, 0>(131, 64);
}

TEST(SoftsignGradKernelTest, Bf16DoubleBufferSpecialAndTail)
{
    RunCase<bfloat16_t, 1>(1031, 256);
}

} // namespace
