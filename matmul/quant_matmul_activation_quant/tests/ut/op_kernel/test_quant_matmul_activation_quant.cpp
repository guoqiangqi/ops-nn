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
#include <vector>
#include "gtest/gtest.h"
#include <unistd.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "arch35/quant_matmul_activation_quant.cpp"
#include "arch35/quant_matmul_activation_quant_tiling_data.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using namespace std;

// Kernel declaration — matches the op's kernel source
extern "C" __global__ __aicore__ void quant_matmul_activation_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
    GM_ADDR tilingGM);

// ============================================================================
// Test fixture: Kernel unit tests
// ============================================================================
class QuantMatmulActivationQuantKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "QuantMatmulActivationQuantKernelTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "QuantMatmulActivationQuantKernelTest TearDown" << endl;
#ifdef __CCE_KT_TEST__
        kernel_ut::CleanGeneratedBinFiles("./quant_matmul_activation_quant_data");
#endif
    }
};

// ---------------------------------------------------------------------------
// Kernel test case 1: basic matmul, no transpose, no bias, gelu_tanh, OCP
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantKernelTest, kernel_basic_ff_nobias_e4m3)
{
#ifdef __CCE_KT_TEST__
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    const size_t M = 128;
    const size_t K = 512;
    const size_t N = 256;
    const size_t k0 = 16;
    const size_t n0 = 16;

    // Memory sizes (FP8 = 1 byte, E8M0 = 1 byte, FP32 = 4 bytes)
    size_t x1Size      = M * K * sizeof(uint8_t);
    size_t x2Size      = (K / k0) * (N / n0) * k0 * n0 * sizeof(uint8_t);
    size_t x1ScaleSize = M * (K / 32) * sizeof(uint8_t);
    size_t x2ScaleSize = (K / 32) * N * sizeof(uint8_t);
    size_t biasSize    = N * sizeof(float);
    size_t ySize       = M * N * sizeof(uint8_t);
    size_t yScaleSize  = M * ((N + 31) / 32 / 2) * 2 * sizeof(uint8_t);

    size_t sysWorkspaceSize = 32 * 1024 * 1024;
    size_t allWorkspaceSize = sysWorkspaceSize;
    size_t tilingSize = sizeof(QMMAQ::QuantMatmulActivationQuantTilingData);

    // Setup test environment and generate data
    kernel_ut::SetupTestEnvironment(
        "matmul/quant_matmul_activation_quant/tests/ut/op_kernel/quant_matmul_activation_quant_data",
        "quant_matmul_activation_quant_data");
    kernel_ut::RunGenData("./quant_matmul_activation_quant_data", {"'128'", "'512'", "'256'", "'0'", "'0'", "'0'"});

    string path = kernel_ut::GetTestWorkDir();

    // Allocate GM memory
    uint8_t* x1GM      = (uint8_t*)AscendC::GmAlloc(x1Size);
    uint8_t* x2GM      = (uint8_t*)AscendC::GmAlloc(x2Size);
    uint8_t* x1ScaleGM = (uint8_t*)AscendC::GmAlloc(x1ScaleSize);
    uint8_t* x2ScaleGM = (uint8_t*)AscendC::GmAlloc(x2ScaleSize);
    uint8_t* biasGM    = (uint8_t*)AscendC::GmAlloc(biasSize);
    uint8_t* yGM       = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* yScaleGM  = (uint8_t*)AscendC::GmAlloc(yScaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    uint8_t* tiling    = (uint8_t*)AscendC::GmAlloc(tilingSize);

    // Load input data from generated .bin files
    ReadFile(path + "/quant_matmul_activation_quant_data/x1.bin", x1Size, x1GM, x1Size);
    ReadFile(path + "/quant_matmul_activation_quant_data/x2.bin", x2Size, x2GM, x2Size);
    ReadFile(path + "/quant_matmul_activation_quant_data/x1_scale.bin", x1ScaleSize, x1ScaleGM, x1ScaleSize);
    ReadFile(path + "/quant_matmul_activation_quant_data/x2_scale.bin", x2ScaleSize, x2ScaleGM, x2ScaleSize);

    // Mock tiling data
    QMMAQ::QuantMatmulActivationQuantTilingData* tilingData =
        reinterpret_cast<QMMAQ::QuantMatmulActivationQuantTilingData*>(tiling);

    tilingData->matmulTiling.m         = M;
    tilingData->matmulTiling.n         = N;
    tilingData->matmulTiling.k         = K;
    tilingData->matmulTiling.baseM     = 64;
    tilingData->matmulTiling.baseN     = 64;
    tilingData->matmulTiling.baseK     = 64;
    tilingData->matmulTiling.scaleKL1   = 512;
    tilingData->matmulTiling.stepKa    = 4;
    tilingData->matmulTiling.stepKb    = 4;
    tilingData->matmulTiling.scaleFactorA = 1;
    tilingData->matmulTiling.scaleFactorB = 1;
    tilingData->matmulTiling.nBufferNum = 1;
    tilingData->matmulTiling.isBias    = 0;
    tilingData->matmulTiling.dbL0C     = 0;
    tilingData->matmulTiling.reserved  = 0;

    tilingData->params.batchA = 1;
    tilingData->params.batchB = 1;
    tilingData->params.batchC = 1;

    tilingData->adaptiveSlidingWin.mTailTile         = 0;
    tilingData->adaptiveSlidingWin.nTailTile         = 0;
    tilingData->adaptiveSlidingWin.mBaseTailSplitCnt  = 1;
    tilingData->adaptiveSlidingWin.nBaseTailSplitCnt  = 1;
    tilingData->adaptiveSlidingWin.mTailMain         = 0;
    tilingData->adaptiveSlidingWin.nTailMain         = 0;

    tilingData->activationType = QMMAQ::GeluAlg::TANH;
    tilingData->scaleAlg       = QMMAQ::QuantAlg::OCP;
    tilingData->roundMode      = QMMAQ::MX_QUANT_ROUND_MODE::RINT;
    tilingData->dstTypeMax     = 6.0f;

    // Kernel wrapper — A_TRANS=0, B_TRANS=0, FULL_LOAD_MODE=0
    auto kernelWrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
                            GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale,
                            GM_ADDR workspace, GM_ADDR tiling) {
        ::quant_matmul_activation_quant<0, 0, 0>(
            x1, x2, x1_scale, x2_scale, bias, y, y_scale, workspace, tiling);
    };

    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(1004);
    ICPU_RUN_KF(kernelWrapper, blockDim,
                x1GM, x2GM, x1ScaleGM, x2ScaleGM, biasGM, yGM, yScaleGM, workspace, tiling);

    // Write output for comparison
    WriteFile(path + "/quant_matmul_activation_quant_data/output.bin", yGM, ySize);
    WriteFile(path + "/quant_matmul_activation_quant_data/output_scale.bin", yScaleGM, yScaleSize);

    // Compare against golden
    int cmpRet = system(("cd " + path + "/quant_matmul_activation_quant_data && "
                         "python3 compare_data.py 128 512 256").c_str());
    EXPECT_EQ(cmpRet, 0);

    // Free GM memory
    AscendC::GmFree(x1GM);
    AscendC::GmFree(x2GM);
    AscendC::GmFree(x1ScaleGM);
    AscendC::GmFree(x2ScaleGM);
    AscendC::GmFree(biasGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(yScaleGM);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
#else
    GTEST_SKIP() << "Kernel test requires __CCE_KT_TEST__ environment";
#endif
}

// ---------------------------------------------------------------------------
// Kernel test case 2: transpose X2, with bias, gelu_erf, cuBLAS
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantKernelTest, kernel_transposeX2_bias_e4m3)
{
#ifdef __CCE_KT_TEST__
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    const size_t M = 64;
    const size_t K = 256;
    const size_t N = 512;
    const size_t k0 = 16;
    const size_t n0 = 16;

    size_t x1Size      = M * K * sizeof(uint8_t);
    size_t x2Size      = (N / k0) * (K / n0) * k0 * n0 * sizeof(uint8_t);
    size_t x1ScaleSize = M * (K / 32) * sizeof(uint8_t);
    size_t x2ScaleSize = (K / 32) * N * sizeof(uint8_t);
    size_t biasSize    = N * sizeof(float);
    size_t ySize       = M * N * sizeof(uint8_t);
    size_t yScaleSize  = M * ((N + 31) / 32 / 2) * 2 * sizeof(uint8_t);

    size_t sysWorkspaceSize = 32 * 1024 * 1024;
    size_t allWorkspaceSize = sysWorkspaceSize;
    size_t tilingSize = sizeof(QMMAQ::QuantMatmulActivationQuantTilingData);

    kernel_ut::SetupTestEnvironment(
        "matmul/quant_matmul_activation_quant/tests/ut/op_kernel/quant_matmul_activation_quant_data",
        "quant_matmul_activation_quant_data");
    kernel_ut::RunGenData("./quant_matmul_activation_quant_data", {"'64'", "'256'", "'512'", "'0'", "'1'", "'1'"});

    string path = kernel_ut::GetTestWorkDir();

    uint8_t* x1GM      = (uint8_t*)AscendC::GmAlloc(x1Size);
    uint8_t* x2GM      = (uint8_t*)AscendC::GmAlloc(x2Size);
    uint8_t* x1ScaleGM = (uint8_t*)AscendC::GmAlloc(x1ScaleSize);
    uint8_t* x2ScaleGM = (uint8_t*)AscendC::GmAlloc(x2ScaleSize);
    uint8_t* biasGM    = (uint8_t*)AscendC::GmAlloc(biasSize);
    uint8_t* yGM       = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* yScaleGM  = (uint8_t*)AscendC::GmAlloc(yScaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    uint8_t* tiling    = (uint8_t*)AscendC::GmAlloc(tilingSize);

    ReadFile(path + "/quant_matmul_activation_quant_data/x1.bin", x1Size, x1GM, x1Size);
    ReadFile(path + "/quant_matmul_activation_quant_data/x2.bin", x2Size, x2GM, x2Size);
    ReadFile(path + "/quant_matmul_activation_quant_data/x1_scale.bin", x1ScaleSize, x1ScaleGM, x1ScaleSize);
    ReadFile(path + "/quant_matmul_activation_quant_data/x2_scale.bin", x2ScaleSize, x2ScaleGM, x2ScaleSize);
    ReadFile(path + "/quant_matmul_activation_quant_data/bias.bin", biasSize, biasGM, biasSize);

    QMMAQ::QuantMatmulActivationQuantTilingData* tilingData =
        reinterpret_cast<QMMAQ::QuantMatmulActivationQuantTilingData*>(tiling);

    tilingData->matmulTiling.m         = M;
    tilingData->matmulTiling.n         = N;
    tilingData->matmulTiling.k         = K;
    tilingData->matmulTiling.baseM     = 64;
    tilingData->matmulTiling.baseN     = 128;
    tilingData->matmulTiling.baseK     = 64;
    tilingData->matmulTiling.scaleKL1   = 256;
    tilingData->matmulTiling.stepKa    = 8;
    tilingData->matmulTiling.stepKb    = 4;
    tilingData->matmulTiling.scaleFactorA = 1;
    tilingData->matmulTiling.scaleFactorB = 1;
    tilingData->matmulTiling.nBufferNum = 1;
    tilingData->matmulTiling.isBias    = 1;
    tilingData->matmulTiling.dbL0C     = 0;
    tilingData->matmulTiling.reserved  = 0;

    tilingData->params.batchA = 1;
    tilingData->params.batchB = 1;
    tilingData->params.batchC = 1;

    tilingData->adaptiveSlidingWin.mTailTile         = 0;
    tilingData->adaptiveSlidingWin.nTailTile         = 0;
    tilingData->adaptiveSlidingWin.mBaseTailSplitCnt  = 1;
    tilingData->adaptiveSlidingWin.nBaseTailSplitCnt  = 1;
    tilingData->adaptiveSlidingWin.mTailMain         = 0;
    tilingData->adaptiveSlidingWin.nTailMain         = 0;

    tilingData->activationType = QMMAQ::GeluAlg::ERF;
    tilingData->scaleAlg       = QMMAQ::QuantAlg::BLAS;
    tilingData->roundMode      = QMMAQ::MX_QUANT_ROUND_MODE::RINT;
    tilingData->dstTypeMax     = 6.0f;

    auto kernelWrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
                            GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale,
                            GM_ADDR workspace, GM_ADDR tiling) {
        ::quant_matmul_activation_quant<0, 1, 0>(
            x1, x2, x1_scale, x2_scale, bias, y, y_scale, workspace, tiling);
    };

    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(1004);
    ICPU_RUN_KF(kernelWrapper, blockDim,
                x1GM, x2GM, x1ScaleGM, x2ScaleGM, biasGM, yGM, yScaleGM, workspace, tiling);

    WriteFile(path + "/quant_matmul_activation_quant_data/output.bin", yGM, ySize);
    WriteFile(path + "/quant_matmul_activation_quant_data/output_scale.bin", yScaleGM, yScaleSize);

    int cmpRet = system(("cd " + path + "/quant_matmul_activation_quant_data && "
                         "python3 compare_data.py 64 256 512").c_str());
    EXPECT_EQ(cmpRet, 0);

    AscendC::GmFree(x1GM);
    AscendC::GmFree(x2GM);
    AscendC::GmFree(x1ScaleGM);
    AscendC::GmFree(x2ScaleGM);
    AscendC::GmFree(biasGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(yScaleGM);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
#else
    GTEST_SKIP() << "Kernel test requires __CCE_KT_TEST__ environment";
#endif
}
