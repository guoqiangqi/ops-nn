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
#include <iostream>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/elu_grad_v2.h"
#include "../../../op_kernel/elu_grad_v2_tiling_data.h"
#include "../../../op_kernel/elu_grad_v2_tiling_key.h"

namespace {
template <typename T>
T FromFloat(float value)
{
    return static_cast<T>(value);
}

template <typename T>
float ToFloat(T value)
{
    return static_cast<float>(value);
}

float EluGradReference(float grad, float x, float alpha, float scale, float inputScale, bool isResult)
{
    if (x > 0.0F) {
        return grad * scale;
    }
    if (isResult) {
        return grad * inputScale * (x + alpha * scale);
    }
    return grad * alpha * scale * inputScale * std::exp(x * inputScale);
}

template <typename T>
float GetTolerance()
{
    if constexpr (std::is_same_v<T, float>) {
        return 1e-4F;
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return 1.5e-1F;
    }
    return 5e-2F;
}

template <typename T, typename LaunchFn>
void RunKernelAndCheck(
    const std::vector<float>& gradsData, const std::vector<float>& activationsData, float alpha, float scale,
    float inputScale, bool isResult, LaunchFn&& launchFn)
{
    ASSERT_EQ(gradsData.size(), activationsData.size());
    const size_t numel = gradsData.size();
    const size_t gradsBytes = numel * sizeof(T);
    const size_t activationsBytes = numel * sizeof(T);
    const size_t outputBytes = numel * sizeof(T);

    auto* grads = reinterpret_cast<T*>(AscendC::GmAlloc(gradsBytes));
    auto* activations = reinterpret_cast<T*>(AscendC::GmAlloc(activationsBytes));
    auto* output = reinterpret_cast<T*>(AscendC::GmAlloc(outputBytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024 * 1024));
    auto* tiling = reinterpret_cast<EluGradV2TilingData*>(AscendC::GmAlloc(sizeof(EluGradV2TilingData)));

    ASSERT_NE(grads, nullptr);
    ASSERT_NE(activations, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    for (size_t i = 0; i < numel; ++i) {
        grads[i] = FromFloat<T>(gradsData[i]);
        activations[i] = FromFloat<T>(activationsData[i]);
        output[i] = FromFloat<T>(0.0F);
    }

    tiling->totalLength = static_cast<uint32_t>(numel);
    tiling->tileDataNum = static_cast<uint32_t>(numel);
    tiling->coreNum = 1U;
    tiling->bigCoreNum = 0U;
    tiling->bigCoreDataNum = static_cast<uint32_t>(numel);
    tiling->smallCoreDataNum = static_cast<uint32_t>(numel);
    tiling->lastCoreDataNum = static_cast<uint32_t>(numel);
    tiling->bufferOpen = 0U;
    tiling->computeChunk = ELU_GRAD_V2_FLOAT_EXP_COMPUTE_CHUNK;
    tiling->alpha = alpha;
    tiling->scale = scale;
    tiling->inputScale = inputScale;
    tiling->isResult = static_cast<uint8_t>(isResult);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    launchFn(
        reinterpret_cast<uint8_t*>(grads), reinterpret_cast<uint8_t*>(activations), reinterpret_cast<uint8_t*>(output),
        workspace, reinterpret_cast<uint8_t*>(tiling));

    for (size_t i = 0; i < numel; ++i) {
        const float expected =
            EluGradReference(gradsData[i], activationsData[i], alpha, scale, inputScale, isResult);
        EXPECT_NEAR(ToFloat(output[i]), expected, GetTolerance<T>()) << "index=" << i;
    }

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

template <typename T, bool isResult>
void LaunchGeneric(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    AscendC::TPipe pipe;
    auto* tilingData = reinterpret_cast<EluGradV2TilingData*>(tiling);
    NsEluGradV2::KernelEluGradV2<T, isResult> op;
    op.Init(grads, activations, y, tilingData, &pipe);
    op.Process();
}

template <typename T, bool isResult>
void LaunchSingleTile(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    AscendC::TPipe pipe;
    auto* tilingData = reinterpret_cast<EluGradV2TilingData*>(tiling);
    NsEluGradV2::KernelEluGradV2SingleTile<T, isResult> op;
    op.Init(grads, activations, y, tilingData, &pipe);
    op.Process();
}

template <bool isResult>
void LaunchFloat16Fast(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    AscendC::TPipe pipe;
    auto* tilingData = reinterpret_cast<EluGradV2TilingData*>(tiling);
    NsEluGradV2::KernelEluGradV2Float16AlignedFast<half, isResult> op;
    op.Init(grads, activations, y, tilingData, &pipe);
    op.Process();
}

template <bool isResult>
void LaunchMixedFast(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    AscendC::TPipe pipe;
    auto* tilingData = reinterpret_cast<EluGradV2TilingData*>(tiling);
    NsEluGradV2::KernelEluGradV2MixedAlignedFast<bfloat16_t, isResult> op;
    op.Init(grads, activations, y, tilingData, &pipe);
    op.Process();
}

}  // namespace

class EluGradV2KernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "EluGradV2KernelTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "EluGradV2KernelTest TearDown" << std::endl;
    }
};

TEST_F(EluGradV2KernelTest, SafeExpModeAccuracy)
{
    RunKernelAndCheck<float>(
        {1.0F, -2.0F, 0.5F, 1.5F, -0.75F, 2.0F, 0.1F, -0.2F},
        {-2.0F, -1.0F, -0.5F, 0.0F, 0.2F, 0.5F, 1.0F, 2.0F}, 1.3F, 0.8F, 1.1F, false,
        [](GM_ADDR grads, GM_ADDR acts, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
            ICPU_RUN_KF(LaunchGeneric<float, false>, 1U, grads, acts, y, workspace, tiling);
        });
}

TEST_F(EluGradV2KernelTest, SafeResultModeAccuracy)
{
    RunKernelAndCheck<float>(
        {1.0F, -2.0F, 0.5F, 1.5F, -0.75F, 2.0F, 0.1F, -0.2F},
        {-0.8F, -0.2F, 0.0F, 0.3F, 0.5F, 1.0F, -0.4F, 2.0F}, 1.2F, 1.1F, 0.9F, true,
        [](GM_ADDR grads, GM_ADDR acts, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
            ICPU_RUN_KF(LaunchGeneric<float, true>, 1U, grads, acts, y, workspace, tiling);
        });
}

TEST_F(EluGradV2KernelTest, SingleTileExpModeAccuracy)
{
    RunKernelAndCheck<float>(
        {1.0F, 2.0F, -1.0F, 0.25F}, {-1.5F, -0.5F, 0.25F, 1.0F}, 1.1F, 0.7F, 1.2F, false,
        [](GM_ADDR grads, GM_ADDR acts, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
            ICPU_RUN_KF(LaunchSingleTile<float, false>, 1U, grads, acts, y, workspace, tiling);
        });
}

TEST_F(EluGradV2KernelTest, SingleTileResultModeAccuracy)
{
    RunKernelAndCheck<float>(
        {1.0F, 2.0F, -1.0F, 0.25F}, {-0.4F, -0.1F, 0.25F, 1.0F}, 1.1F, 0.7F, 1.2F, true,
        [](GM_ADDR grads, GM_ADDR acts, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
            ICPU_RUN_KF(LaunchSingleTile<float, true>, 1U, grads, acts, y, workspace, tiling);
        });
}

TEST_F(EluGradV2KernelTest, Float16ExpFastModeAccuracy)
{
    std::vector<float> grads(128U, 1.0F);
    std::vector<float> acts(128U, -0.5F);
    acts[1] = 0.25F;
    acts[2] = 1.0F;
    RunKernelAndCheck<half>(
        grads, acts, 1.0F, 1.0F, 1.0F, false,
        [](GM_ADDR gradsAddr, GM_ADDR actsAddr, GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tilingAddr) {
            ICPU_RUN_KF(LaunchFloat16Fast<false>, 1U, gradsAddr, actsAddr, yAddr, workspace, tilingAddr);
        });
}

TEST_F(EluGradV2KernelTest, Float16ResultFastModeAccuracy)
{
    std::vector<float> grads(128U, 0.5F);
    std::vector<float> acts(128U, -0.25F);
    acts[3] = 0.4F;
    acts[4] = 1.0F;
    RunKernelAndCheck<half>(
        grads, acts, 1.0F, 1.0F, 1.0F, true,
        [](GM_ADDR gradsAddr, GM_ADDR actsAddr, GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tilingAddr) {
            ICPU_RUN_KF(LaunchFloat16Fast<true>, 1U, gradsAddr, actsAddr, yAddr, workspace, tilingAddr);
        });
}

TEST_F(EluGradV2KernelTest, MixedExpFastModeAccuracy)
{
    std::vector<float> grads(128U, 1.0F);
    std::vector<float> acts(128U, -0.5F);
    acts[5] = 0.25F;
    acts[6] = 1.0F;
    RunKernelAndCheck<bfloat16_t>(
        grads, acts, 1.2F, 0.8F, 1.1F, false,
        [](GM_ADDR gradsAddr, GM_ADDR actsAddr, GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tilingAddr) {
            ICPU_RUN_KF(LaunchMixedFast<false>, 1U, gradsAddr, actsAddr, yAddr, workspace, tilingAddr);
        });
}

TEST_F(EluGradV2KernelTest, MixedResultFastModeAccuracy)
{
    std::vector<float> grads(128U, 0.75F);
    std::vector<float> acts(128U, -0.3F);
    acts[7] = 0.2F;
    acts[8] = 1.0F;
    RunKernelAndCheck<bfloat16_t>(
        grads, acts, 1.2F, 0.8F, 1.1F, true,
        [](GM_ADDR gradsAddr, GM_ADDR actsAddr, GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tilingAddr) {
            ICPU_RUN_KF(LaunchMixedFast<true>, 1U, gradsAddr, actsAddr, yAddr, workspace, tilingAddr);
        });
}
