/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include <unistd.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"

#include "../matmul_emu_split_weight_tiling_def.h"
#include "arch35/matmul_emu_split_weight_tiling_key.h"
#include "arch35/matmul_emu_split_weight.cpp"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"
using namespace std;

constexpr int32_t TEST_M = 128;
constexpr int32_t TEST_N = 128;
constexpr int32_t TEST_K = 256;
constexpr int32_t TEST_BASE_M = 128;
constexpr int32_t TEST_BASE_N = 128;
constexpr int32_t TEST_BASE_K = 64;
constexpr int32_t TEST_K_L1 = 64;
constexpr int32_t TEST_USED_CORE_NUM = 1;
constexpr int32_t KERNEL_RUN_CORE_NUM = 2;

constexpr uint64_t TILING_KEY_NO_TRANS = 0UL;

constexpr float TEST_SCALE = 0.00390625f;

class matmul_emu_split_weight_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "matmul_emu_split_weight_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "matmul_emu_split_weight_test TearDown" << endl; }
};

#ifdef __CCE_KT_TEST__
static void InitTiling(MatmulEmuSplitWeightTilingData* tilingData, int32_t M, int32_t N, int32_t K)
{
    tilingData->m = static_cast<uint32_t>(M);
    tilingData->n = static_cast<uint32_t>(N);
    tilingData->k = static_cast<uint32_t>(K);
    tilingData->baseM = static_cast<uint32_t>(TEST_BASE_M);
    tilingData->baseN = static_cast<uint32_t>(TEST_BASE_N);
    tilingData->baseK = static_cast<uint32_t>(TEST_BASE_K);
    tilingData->kL1 = static_cast<uint32_t>(TEST_K_L1);
    tilingData->usedCoreNum = static_cast<uint32_t>(TEST_USED_CORE_NUM);
    tilingData->transX = 0;
    tilingData->transW = 0;
    tilingData->yDtype = 0;
    tilingData->scale = TEST_SCALE;
}
#endif

TEST_F(matmul_emu_split_weight_test, test_case_bf16_fp32_no_trans)
{
#ifdef __CCE_KT_TEST__
    int32_t M = TEST_M;
    int32_t N = TEST_N;
    int32_t K = TEST_K;
    size_t xSize = static_cast<size_t>(M) * K * sizeof(uint16_t);
    size_t wSize = static_cast<size_t>(K) * N * sizeof(uint16_t);
    size_t ySize = static_cast<size_t>(M) * N * sizeof(float);
    size_t tilingDataSize = sizeof(MatmulEmuSplitWeightTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* wHigh = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* wLow = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memset_s(x, xSize, 0, xSize);
    memset_s(wHigh, wSize, 0, wSize);
    memset_s(wLow, wSize, 0, wSize);
    memset_s(y, ySize, 0, ySize);
    memset_s(workSpace, ySize, 0, ySize);

    auto* tilingData = reinterpret_cast<MatmulEmuSplitWeightTilingData*>(tiling);
    memset_s(tilingData, tilingDataSize, 0, tilingDataSize);
    InitTiling(tilingData, M, N, K);

    ICPU_SET_TILING_KEY(TILING_KEY_NO_TRANS);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    auto matmul_emu_split_weight_wrapper = [](GM_ADDR x, GM_ADDR wHigh, GM_ADDR wLow, GM_ADDR y, GM_ADDR workspace,
                                              GM_ADDR tiling) {
        ::matmul_emu_split_weight<0, MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS, MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS>(
            x, wHigh, wLow, y, workspace, tiling);
    };

    ICPU_RUN_KF(matmul_emu_split_weight_wrapper, KERNEL_RUN_CORE_NUM, x, wHigh, wLow, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(wHigh);
    AscendC::GmFree(wLow);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
#endif
}

TEST_F(matmul_emu_split_weight_test, test_case_bf16_fp32_small_shape)
{
#ifdef __CCE_KT_TEST__
    int32_t M = 16;
    int32_t N = 64;
    int32_t K = 64;
    size_t xSize = static_cast<size_t>(M) * K * sizeof(uint16_t);
    size_t wSize = static_cast<size_t>(K) * N * sizeof(uint16_t);
    size_t ySize = static_cast<size_t>(M) * N * sizeof(float);
    size_t tilingDataSize = sizeof(MatmulEmuSplitWeightTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* wHigh = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* wLow = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memset_s(x, xSize, 0, xSize);
    memset_s(wHigh, wSize, 0, wSize);
    memset_s(wLow, wSize, 0, wSize);
    memset_s(y, ySize, 0, ySize);
    memset_s(workSpace, ySize, 0, ySize);

    auto* tilingData = reinterpret_cast<MatmulEmuSplitWeightTilingData*>(tiling);
    memset_s(tilingData, tilingDataSize, 0, tilingDataSize);
    InitTiling(tilingData, M, N, K);
    tilingData->baseM = static_cast<uint32_t>(M);
    tilingData->baseN = static_cast<uint32_t>(N);
    tilingData->baseK = static_cast<uint32_t>(K);
    tilingData->kL1 = static_cast<uint32_t>(K);

    ICPU_SET_TILING_KEY(TILING_KEY_NO_TRANS);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    auto matmul_emu_split_weight_wrapper = [](GM_ADDR x, GM_ADDR wHigh, GM_ADDR wLow, GM_ADDR y, GM_ADDR workspace,
                                              GM_ADDR tiling) {
        ::matmul_emu_split_weight<0, MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS, MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS>(
            x, wHigh, wLow, y, workspace, tiling);
    };

    ICPU_RUN_KF(matmul_emu_split_weight_wrapper, KERNEL_RUN_CORE_NUM, x, wHigh, wLow, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(wHigh);
    AscendC::GmFree(wLow);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
#endif
}
