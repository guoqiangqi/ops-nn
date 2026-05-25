/*
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "intern_vl_add_rms_norm_tiling_def.h"

extern "C" __global__ __aicore__ void intern_vl_add_rms_norm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR residual_out,
    GM_ADDR workspace, GM_ADDR tiling);

class InternVlAddRmsNormKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "InternVlAddRmsNormKernelTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "InternVlAddRmsNormKernelTest TearDown" << std::endl;
    }
};

TEST_F(InternVlAddRmsNormKernelTest, float32_basic)
{
    constexpr uint32_t elemNum = 16;
    constexpr uint32_t gammaNum = 8;

    std::vector<float> xHost = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<float> residualHost = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<float> gammaHost = {1, 1, 1, 1, 1, 1, 1, 1};

    auto* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(elemNum * sizeof(float)));
    auto* residual = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(elemNum * sizeof(float)));
    auto* gamma = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(gammaNum * sizeof(float)));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(elemNum * sizeof(float)));
    auto* residualOut = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(elemNum * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(optiling::InternVlAddRmsNormTilingData)));

    memcpy(x, xHost.data(), elemNum * sizeof(float));
    memcpy(residual, residualHost.data(), elemNum * sizeof(float));
    memcpy(gamma, gammaHost.data(), gammaNum * sizeof(float));

    auto* tilingData = reinterpret_cast<optiling::InternVlAddRmsNormTilingData*>(tiling);
    tilingData->batch = 2;
    tilingData->seq_len = 1;
    tilingData->hidden_size = 8;
    tilingData->tile_size = 8;
    tilingData->tile_num = 1;
    tilingData->dtype_size = 4;
    tilingData->total_size = elemNum * sizeof(float);
    tilingData->eps = 1e-6f;
    tilingData->block_num = 1;
    tilingData->tokens_per_core = 2;

    ICPU_SET_TILING_KEY(20);
    ICPU_RUN_KF(intern_vl_add_rms_norm, 1, x, residual, gamma, y, residualOut, workspace, tiling);

    auto* yOut = reinterpret_cast<float*>(y);
    auto* residualOutHost = reinterpret_cast<float*>(residualOut);

    for (uint32_t i = 0; i < elemNum; ++i) {
        EXPECT_NEAR(residualOutHost[i], xHost[i] + residualHost[i], 1e-5);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(residual);
    AscendC::GmFree(gamma);
    AscendC::GmFree(y);
    AscendC::GmFree(residualOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
