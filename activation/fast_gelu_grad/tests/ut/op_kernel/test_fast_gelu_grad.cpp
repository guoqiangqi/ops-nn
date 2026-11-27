/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

#include "../../../op_kernel/fast_gelu_grad.cpp"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void fast_gelu_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR z, GM_ADDR workspace,
                                                     GM_ADDR tiling);

class fast_gelu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "fast_gelu_grad_test SetUp\n" << endl; }
    static void TearDownTestCase()
    {
        cout << "fast_gelu_grad TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./fast_gelu_grad_data");
    }
};

TEST_F(fast_gelu_grad_test, test_case_fp32_1)
{
    size_t dyByteSize = 256 * sizeof(float);
    size_t xByteSize = 256 * sizeof(float);
    size_t zByteSize = 256 * sizeof(float);
    size_t tiling_data_size = sizeof(EleBaseTilingDataV2);

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dyByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    kernel_ut::SetupTestEnvironment("activation/fast_gelu_grad/tests/ut/op_kernel/fast_gelu_grad_data",
                                    "fast_gelu_grad_data");
    ASSERT_TRUE(kernel_ut::RunGenData("./fast_gelu_grad_data", {"'(256)'", "float32"}));

    std::string path = kernel_ut::GetTestWorkDir();

    EleBaseTilingDataV2* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2*>(tiling);

    tilingDatafromBin->dim0 = 256;
    tilingDatafromBin->coreNum = 1;
    tilingDatafromBin->ubFormer = 1024;
    tilingDatafromBin->blockFormer = 256;
    tilingDatafromBin->blockNum = 1;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = 256;
    tilingDatafromBin->ubTailOfTailBlock = 256;
    tilingDatafromBin->elemNum = 256;
    tilingDatafromBin->scheMode = 0;
    ReadFile(path + "/fast_gelu_grad_data/input_dy.bin", dyByteSize, dy, dyByteSize);
    ReadFile(path + "/fast_gelu_grad_data/input_x.bin", xByteSize, x, xByteSize);
    auto KernelFastGeluGrad = [](GM_ADDR dy, GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
        ::fast_gelu_grad<0, TPL_FP32>(dy, x, z, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(1003);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFastGeluGrad, blockDim, dy, x, z, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/fast_gelu_grad_data/output.bin", z, zByteSize);

    const float* actual = reinterpret_cast<const float*>(z);
    const float* inputX = reinterpret_cast<const float*>(x);
    const float* inputDy = reinterpret_cast<const float*>(dy);
    for (size_t i = 0; i < zByteSize / sizeof(float); ++i) {
        const long double scaled = 1.702L * static_cast<long double>(inputX[i]);
        const long double smallExp = std::exp(-std::fabs(scaled));
        const long double sigmoid = inputX[i] >= 0.0f ? 1.0L / (1.0L + smallExp) : smallExp / (1.0L + smallExp);
        const long double expected = static_cast<long double>(inputDy[i]) * sigmoid *
                                     (1.0L + scaled * (1.0L - sigmoid));
        EXPECT_TRUE(std::isfinite(actual[i])) << "index=" << i;
        EXPECT_NEAR(static_cast<long double>(actual[i]), expected, 1e-6L + 1e-5L * std::fabs(expected))
            << "index=" << i << " x=" << inputX[i] << " dy=" << inputDy[i];
    }

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(z);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
