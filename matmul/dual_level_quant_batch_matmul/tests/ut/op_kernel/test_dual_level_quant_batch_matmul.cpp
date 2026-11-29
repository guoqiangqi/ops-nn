/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <algorithm>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include <iostream>
#include <sstream>
#include <string>

#include "data_utils.h"
#include "string.h"
#include "tikicpulib.h"
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510)
#include "blaze_kernel_stub.h"
#endif
#include "dual_level_quant_batch_matmul_tiling_key.h"
#include "arch35/dual_level_quant_batch_matmul.cpp"
#endif

#include <cstdint>

using namespace std;

template <int SOC_VERSION_TYPE, int SUB_SOC_VERSION_TYPE, int TEMPLATE_CUSTOM, int LEVEL1_QUANT_TYPE,
          int LEVEL0_QUANT_TYPE, bool TRANS_A, bool TRANS_B, bool HAS_BIAS, bool IS_WEIGHT_NZ>
__global__ __aicore__ void dual_level_quant_batch_matmul(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale,
                                                         GM_ADDR x1Level1Scale, GM_ADDR x2Level0Scale,
                                                         GM_ADDR x2Level1Scale, GM_ADDR bias, GM_ADDR y,
                                                         GM_ADDR workspace, GM_ADDR tiling);

class TestDualLevelQuantBatchMatmul : public testing::Test {};

#if defined(__CCE_KT_TEST__) && (!defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510))
namespace {
using BlazeAdapter = DualLevelQuantBatchMatmul::Arch35::DualLevelQuantBatchMatmulBlaze<
    DTYPE_X1, DTYPE_X2, DTYPE_Y, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn, asc::te::nd_ext_layout_ptn>;

// Own CPU-debug GM buffers even when a numerical assertion fails.
struct GmDeleter {
    void operator()(uint8_t* address) const { AscendC::GmFree(address); }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocateGm(size_t bytes)
{
    return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
}

template <bool HasBias, bool CustomTiles = false>
void RunBlazeCase(uint32_t m, uint32_t n, uint32_t k, uint32_t baseM, uint32_t baseN)
{
    const uint32_t groups = (k + 511U) / 512U;
    const uint32_t alignedK = (k + 63U) / 64U * 64U;
    const uint32_t alignedN = (n + 15U) / 16U * 16U;
    const size_t aBytes = static_cast<size_t>(m) * alignedK / 2U;
    const size_t bBytes = static_cast<size_t>(alignedN) * alignedK / 2U;
    const size_t saBytes = static_cast<size_t>(m) * alignedK / 32U;
    const size_t sbBytes = static_cast<size_t>(n) * alignedK / 32U;
    auto a = AllocateGm(aBytes);
    auto b = AllocateGm(bBytes);
    auto sa = AllocateGm(saBytes);
    auto sb = AllocateGm(sbBytes);
    auto scaleA = AllocateGm(static_cast<size_t>(m) * groups * sizeof(float));
    auto scaleB = AllocateGm(static_cast<size_t>(groups) * n * sizeof(float));
    auto bias = AllocateGm(n * sizeof(float));
    auto output = AllocateGm((static_cast<size_t>(m) * n + 16U) * sizeof(DTYPE_Y));
    auto tilingGm = AllocateGm(sizeof(DualLevelQuantBatchMatmulBasicTilingData));
    ASSERT_TRUE(a && b && sa && sb && scaleA && scaleB && bias && output && tilingGm);
    // E2M1 code 2 is 1.0; identical values also fill the NZ physical padding.
    memset(a.get(), 0x22, aBytes);
    memset(b.get(), 0x22, bBytes);
    memset(sa.get(), 0x7f, saBytes); // E8M0 exponent 127 = 1.0
    memset(sb.get(), 0x7f, sbBytes);
    auto* s0a = reinterpret_cast<float*>(scaleA.get());
    auto* s0b = reinterpret_cast<float*>(scaleB.get());
    auto* biasValues = reinterpret_cast<float*>(bias.get());
    auto* y = reinterpret_cast<DTYPE_Y*>(output.get());
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t group = 0; group < groups; ++group) {
            s0a[row * groups + group] = (row % 3U + 1U) * (group + 1U) * 0.25f;
        }
    }
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t col = 0; col < n; ++col) {
            s0b[group * n + col] = (col % 5U + 1U) * 0.125f;
        }
    }
    for (uint32_t col = 0; col < n; ++col) {
        biasValues[col] = static_cast<float>(col) * 0.25f;
    }
    std::fill(y, y + static_cast<size_t>(m) * n + 16U, static_cast<DTYPE_Y>(-128.0f));
    DualLevelQuantBatchMatmulBasicTilingData tiling{};
    tiling.mSize = m;
    tiling.nSize = n;
    tiling.kSize = k;
    tiling.mL1Size = baseM;
    tiling.nL1Size = baseN;
    tiling.kL1Size = 512U;
    tiling.level0GroupSize = 512U;
    tiling.hasBias = HasBias;
    tiling.usedCoreNum = 1U;
    tiling.mTailTile = tiling.nTailTile = 1U;
    memcpy(tilingGm.get(), &tiling, sizeof(tiling));
    auto wrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR s0a, GM_ADDR s1a, GM_ADDR s0b, GM_ADDR s1b,
                      GM_ADDR bias, GM_ADDR y, GM_ADDR tilingAddr) {
        if constexpr (CustomTiles) {
            // A 128x128 schedule produces odd transaction counts before the next tile.
            // Exercise the shared kernel contract with an explicit 128x128 schedule.
            AscendC::InitSocState();
            KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
            const auto& data = *reinterpret_cast<const DualLevelQuantBatchMatmulBasicTilingData*>(tilingAddr);
            auto params = BlazeAdapter::MakeParams(data, x1, x2, s0a, s1a, s0b, s1b, bias, y);
            params.schParams.baseM = data.mL1Size;
            params.schParams.baseN = data.nL1Size;
            params.schParams.mTailMain = data.mL1Size;
            params.schParams.nTailMain = data.nL1Size;
            BlazeAdapter::Kernel kernel;
            kernel(params);
        } else {
            ::dual_level_quant_batch_matmul<DLQBMM_SOC_MIX_AIC_1_2, DLQBMM_DEFAULT, DLQBMM_TEMPLATE_BLAZE,
                DLQBMM_QUANT_TYPE_MX, DLQBMM_QUANT_TYPE_PER_GROUP, false, true, HasBias, true>(
                x1, x2, s0a, s1a, s0b, s1b, bias, y, nullptr, tilingAddr);
        }
    };
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(wrapper, 1, a.get(), b.get(), scaleA.get(), sa.get(), scaleB.get(), sb.get(),
                HasBias ? bias.get() : nullptr, output.get(), tilingGm.get());
    // Independent formula for A=B=1: each group contributes its true K length times both L0 scales.
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t col = 0; col < n; ++col) {
            float expected = 0.0f;
            for (uint32_t group = 0; group < groups; ++group) {
                const uint32_t groupK = std::min(512U, k - group * 512U);
                expected += groupK * (s0a[row * groups + group] * s0b[group * n + col]);
            }
            if (HasBias) { expected += biasValues[col]; }
            ASSERT_EQ(static_cast<float>(y[row * n + col]),
                      static_cast<float>(static_cast<DTYPE_Y>(expected))) << "row=" << row << " col=" << col;
        }
    }
    for (uint32_t i = 0; i < 16U; ++i) {
        EXPECT_EQ(static_cast<float>(y[static_cast<size_t>(m) * n + i]), -128.0f);
    }
}
} // namespace

TEST_F(TestDualLevelQuantBatchMatmul, blazeAdapterMapsSharedMmadAndEpilogue)
{
    DualLevelQuantBatchMatmulBasicTilingData tiling{};
    tiling.mSize = 33;
    tiling.nSize = 17;
    tiling.kSize = 64;
    tiling.kL1Size = 64;
    tiling.mL1Size = 64;
    tiling.nL1Size = 32;
    tiling.mTailTile = 2;
    tiling.nTailTile = 1;
    tiling.mBaseTailSplitCnt = tiling.nBaseTailSplitCnt = 3;
    uint8_t addresses[8]{};
    auto params = BlazeAdapter::MakeParams(tiling, addresses, addresses + 1, addresses + 2, addresses + 3,
                                           addresses + 4, addresses + 5, addresses + 6, addresses + 7);
    EXPECT_EQ(params.schParams.baseM, 64);
    EXPECT_EQ(params.schParams.baseN, 32);
    EXPECT_EQ(params.schParams.mBaseTailSplitCnt, 3);
    EXPECT_EQ(params.schParams.nBaseTailSplitCnt, 3);
    EXPECT_EQ(params.schParams.mTailTile, 2);
    EXPECT_EQ(params.mmadParams.scaleAGmAddr, addresses + 3);
    EXPECT_EQ(params.mmadParams.scaleBGmAddr, addresses + 5);
    EXPECT_EQ(params.mmadParams.cGmAddr, addresses + 7);
    EXPECT_EQ(params.mmadParams.biasGmAddr, nullptr);
    EXPECT_EQ(params.epilogueParams.scaleA, reinterpret_cast<float*>(addresses + 2));
    EXPECT_EQ(params.epilogueParams.scaleB, reinterpret_cast<float*>(addresses + 4));
    EXPECT_EQ(params.epilogueParams.output, reinterpret_cast<DTYPE_Y*>(addresses + 7));
    EXPECT_EQ(params.epilogueParams.bias, nullptr);
    tiling.hasBias = true;
    params = BlazeAdapter::MakeParams(tiling, addresses, addresses + 1, addresses + 2, addresses + 3,
                                      addresses + 4, addresses + 5, addresses + 6, addresses + 7);
    EXPECT_EQ(params.epilogueParams.bias, reinterpret_cast<float*>(addresses + 6));
    EXPECT_EQ(params.mmadParams.biasGmAddr, addresses + 6);
}

TEST_F(TestDualLevelQuantBatchMatmul, blazeShortKWithoutWorkspace)
{
    RunBlazeCase<false>(32, 32, 64, 64, 32);
}

TEST_F(TestDualLevelQuantBatchMatmul, blazeMultipleGroupsAndSubtiles)
{
    RunBlazeCase<true>(256, 256, 1024, 256, 256);
}

TEST_F(TestDualLevelQuantBatchMatmul, blazeOddTransactionTilesAndBiasColumnOffsets)
{
    RunBlazeCase<true, true>(32, 384, 512, 128, 128);
}

TEST_F(TestDualLevelQuantBatchMatmul, blazeUnalignedMnk)
{
    RunBlazeCase<false>(33, 17, 1000, 64, 32);
}

TEST_F(TestDualLevelQuantBatchMatmul, blazeScaleWindowHasOneGroupRemainder)
{
    RunBlazeCase<false>(2, 16, 16448, 64, 16);
}
#endif

#if defined(__CCE_KT_TEST__) && (!defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510))
TEST_F(TestDualLevelQuantBatchMatmul, blazeZeroRowSecondAivStillAcknowledges)
{
    RunBlazeCase<true>(1, 17, 1025, 256, 256);
}
#endif
