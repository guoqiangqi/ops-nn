/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>

#include "../../../op_kernel/fused_linear_silu_tiling_data.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

extern "C" __global__ __aicore__ void fused_linear_silu(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class FusedLinearSiluKernelTest : public testing::Test {};

TEST_F(FusedLinearSiluKernelTest, zero_input_bias_one_smoke)
{
#ifdef __CCE_KT_TEST__
    constexpr uint32_t m = 1;
    constexpr uint32_t k = 64;
    constexpr uint32_t n = 1;
    constexpr uint16_t bf16One = 0x3F80;
    constexpr int64_t sysWorkspaceSize = 16 * 1024 * 1024;

    auto *x = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(m * k * sizeof(uint16_t)));
    auto *weight = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(n * k * sizeof(uint16_t)));
    auto *bias = reinterpret_cast<uint16_t *>(AscendC::GmAlloc(n * sizeof(uint16_t)));
    auto *y = reinterpret_cast<uint16_t *>(AscendC::GmAlloc(m * n * sizeof(uint16_t)));
    auto *workspace = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(sysWorkspaceSize));
    auto *tiling = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(sizeof(FusedLinearSiluTilingData)));

    ASSERT_NE(x, nullptr);
    ASSERT_NE(weight, nullptr);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    memset_s(x, m * k * sizeof(uint16_t), 0, m * k * sizeof(uint16_t));
    memset_s(weight, n * k * sizeof(uint16_t), 0, n * k * sizeof(uint16_t));
    memset_s(workspace, sysWorkspaceSize, 0, sysWorkspaceSize);
    bias[0] = bf16One;
    y[0] = 0;

    auto *tilingData = reinterpret_cast<FusedLinearSiluTilingData *>(tiling);
    tilingData->params.m = m;
    tilingData->params.n = n;
    tilingData->params.k = k;
    tilingData->params.baseM = 1;
    tilingData->params.baseN = 1;
    tilingData->params.mBlocks = 1;
    tilingData->params.nBlocks = 1;
    tilingData->params.totalBlocks = 1;
    tilingData->params.activateTileElems = 1;
    tilingData->params.usedCoreNum = 1;

    fused_linear_silu<<<1, nullptr, nullptr>>>(x, weight, reinterpret_cast<GM_ADDR>(bias),
        reinterpret_cast<GM_ADDR>(y), workspace, tiling);

    EXPECT_NE(y[0], 0);
#endif
}

