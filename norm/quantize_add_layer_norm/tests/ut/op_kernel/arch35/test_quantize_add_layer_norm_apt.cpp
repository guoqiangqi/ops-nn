/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quantize_add_layer_norm_apt.cpp
 * \brief ascend950 (arch35/regbase) kernel UT for QuantizeAddLayerNorm, with golden compare.
 *        tiling key layout: 8000 + 100(welford) + bias(1 elewise / 2 brc) + mode(0 mul / 10 div / 20 per_tensor)
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../quantize_add_layer_norm_tiling_def.h"

using namespace std;

extern "C" void quantize_add_layer_norm(uint8_t* x1, uint8_t* x2, uint8_t* gamma, uint8_t* beta, uint8_t* bias,
                                        uint8_t* scales, uint8_t* zeroPoints, uint8_t* y, uint8_t* x,
                                        uint8_t* workspace, uint8_t* tiling);

namespace {
constexpr uint32_t VL_FP32_UT = 64; // vector reg 256B -> 64 fp32 lanes, matches batch_norm/add_layer_norm UTs

int RunGoldenCompare(const std::string& mode)
{
    std::string cmd = "cd ./quantize_add_layer_norm_data/ && python3 compare_data.py 'float32' '" + mode + "'";
    return system(cmd.c_str());
}
} // namespace

class quantize_add_layer_norm_apt_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "quantize_add_layer_norm_apt_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "quantize_add_layer_norm_apt_test TearDown\n" << endl; }
};

// full_load policy: (37, 1300), bias elewise; keys 8001(mul) / 8011(div per_channel) / 8021(per_tensor)
TEST_F(quantize_add_layer_norm_apt_test, test_case_fp32_full_load)
{
    system("cp -rf "
           "../../../../norm/quantize_add_layer_norm/tests/ut/op_kernel/quantize_add_layer_norm_data ./");
    system("chmod -R 755 ./quantize_add_layer_norm_data/");
    system("cd ./quantize_add_layer_norm_data/ && python3 gen_data.py '(37, 1300)' '(1300)' 'float32'");

    int N = 37;
    int D = 1300;
    size_t inputByteSize = N * D * sizeof(float);
    size_t weightByteSize = D * sizeof(float);
    size_t yByteSize = N * D * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormRegbaseTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    std::string fileName = "./quantize_add_layer_norm_data/float32_input_";
    ReadFile(fileName + "x1.bin", inputByteSize, x1, inputByteSize);
    ReadFile(fileName + "x2.bin", inputByteSize, x2, inputByteSize);
    ReadFile(fileName + "gamma.bin", weightByteSize, gamma, weightByteSize);
    ReadFile(fileName + "beta.bin", weightByteSize, beta, weightByteSize);
    ReadFile(fileName + "bias.bin", inputByteSize, bias, inputByteSize);
    ReadFile(fileName + "scales.bin", weightByteSize, scales, weightByteSize);
    ReadFile(fileName + "zero_points.bin", weightByteSize, zeroPoints, weightByteSize);

    QuantizeAddLayerNormRegbaseTilingData* tilingDatafromBin =
        reinterpret_cast<QuantizeAddLayerNormRegbaseTilingData*>(tiling);
    tilingDatafromBin->rowsPerCore = N;
    tilingDatafromBin->rowsPerTailCore = N;
    tilingDatafromBin->rowsPerLoop = N;
    tilingDatafromBin->cols = D;
    tilingDatafromBin->colsPerLoop = D;
    tilingDatafromBin->colsLoopCount = 1;
    tilingDatafromBin->colsTail = D;
    tilingDatafromBin->binaryAddNum = 1024; // FindFloorPowerTwo(1300)
    tilingDatafromBin->binaryAddK = 0;     // 1024 / VL_FP32_UT = 16 <= VL_FP32_UT
    tilingDatafromBin->binaryAddLastNum = 1024 / VL_FP32_UT;
    tilingDatafromBin->eps = 1e-5;
    tilingDatafromBin->outputX = 1;

    std::string outFilePath = "./quantize_add_layer_norm_data/float32_output_";

    // mul mode (tensor scales)
    ICPU_SET_TILING_KEY(8001);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("mul"), 0);

    // div mode (per_channel tensor scales)
    ICPU_SET_TILING_KEY(8011);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("div"), 0);

    // per_tensor mode (scalar scales broadcast)
    ICPU_SET_TILING_KEY(8021);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("per_tensor"), 0);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// welford policy: (37, 13000) cut into 2 cols slices; keys 8101(mul) / 8111(div) / 8121(per_tensor)
TEST_F(quantize_add_layer_norm_apt_test, test_case_fp32_welford)
{
    system("cp -rf "
           "../../../../norm/quantize_add_layer_norm/tests/ut/op_kernel/quantize_add_layer_norm_data ./");
    system("chmod -R 755 ./quantize_add_layer_norm_data/");
    system("cd ./quantize_add_layer_norm_data/ && python3 gen_data.py '(37, 13000)' '(13000)' 'float32'");

    int N = 37;
    int D = 13000;
    int colsPerLoop = 6500;
    size_t inputByteSize = N * D * sizeof(float);
    size_t weightByteSize = D * sizeof(float);
    size_t yByteSize = N * D * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormRegbaseTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    std::string fileName = "./quantize_add_layer_norm_data/float32_input_";
    ReadFile(fileName + "x1.bin", inputByteSize, x1, inputByteSize);
    ReadFile(fileName + "x2.bin", inputByteSize, x2, inputByteSize);
    ReadFile(fileName + "gamma.bin", weightByteSize, gamma, weightByteSize);
    ReadFile(fileName + "beta.bin", weightByteSize, beta, weightByteSize);
    ReadFile(fileName + "bias.bin", inputByteSize, bias, inputByteSize);
    ReadFile(fileName + "scales.bin", weightByteSize, scales, weightByteSize);
    ReadFile(fileName + "zero_points.bin", weightByteSize, zeroPoints, weightByteSize);

    QuantizeAddLayerNormRegbaseTilingData* tilingDatafromBin =
        reinterpret_cast<QuantizeAddLayerNormRegbaseTilingData*>(tiling);
    tilingDatafromBin->rowsPerCore = N;
    tilingDatafromBin->rowsPerTailCore = N;
    tilingDatafromBin->rowsPerLoop = 1;
    tilingDatafromBin->cols = D;
    tilingDatafromBin->colsPerLoop = colsPerLoop;
    tilingDatafromBin->colsLoopCount = 2;
    tilingDatafromBin->colsTail = colsPerLoop; // 13000 % 6500 == 0 -> aligned finalize
    tilingDatafromBin->binaryAddNum = 4096;    // FindFloorPowerTwo(6500)
    tilingDatafromBin->binaryAddK = 0;         // 4096 / VL_FP32_UT = 64 <= VL_FP32_UT
    tilingDatafromBin->binaryAddLastNum = 4096 / VL_FP32_UT;
    tilingDatafromBin->eps = 1e-5;
    tilingDatafromBin->outputX = 1;

    std::string outFilePath = "./quantize_add_layer_norm_data/float32_output_";

    // mul mode (tensor scales)
    ICPU_SET_TILING_KEY(8101);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("mul"), 0);

    // div mode (per_channel tensor scales)
    ICPU_SET_TILING_KEY(8111);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("div"), 0);

    // per_tensor mode (scalar scales broadcast)
    ICPU_SET_TILING_KEY(8121);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    WriteFile(outFilePath + "y.bin", y, yByteSize);
    WriteFile(outFilePath + "x.bin", x, inputByteSize);
    EXPECT_EQ(RunGoldenCompare("per_tensor"), 0);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
