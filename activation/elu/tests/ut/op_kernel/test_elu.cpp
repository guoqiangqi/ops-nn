/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_tiling/kernel_tiling.h"
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#ifndef private
#define private public
#define protected public
#endif
#include "kernel_operator.h"
#undef private
#undef protected
#include <iostream>
#include <vector>
#include <cstdint>

extern "C" __global__ __aicore__ void elu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct EleBaseTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
    uint32_t blockNum;
};

struct EluTilingDataTest {
    EleBaseTilingDataTest baseTiling;
    float alpha;
    float scale;
    float inputScale;
};

class elu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_test TearDown" << endl;
    }
};

TEST_F(elu_test, test_elu_float32_0)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingDataTest)));

    std::string fileName = "./elu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingDataTest* tilingDatafromBin = reinterpret_cast<EluTilingDataTest*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->baseTiling.blockNum = blockDim;
    tilingDatafromBin->alpha = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(elu_test, test_elu_float16_1)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(half)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(half)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingDataTest)));

    std::string fileName = "./elu_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(half), fp);
    fclose(fp);

    EluTilingDataTest* tilingDatafromBin = reinterpret_cast<EluTilingDataTest*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->baseTiling.blockNum = blockDim;
    tilingDatafromBin->alpha = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(half), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float16'");
}

TEST_F(elu_test, test_elu_float32_with_attr)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32' --alpha 0.2 --scale 1.0 --input_scale 1.0");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingDataTest)));

    std::string fileName = "./elu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingDataTest* tilingDatafromBin = reinterpret_cast<EluTilingDataTest*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->baseTiling.blockNum = blockDim;
    tilingDatafromBin->alpha = 0.2f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float32' --alpha 0.2");
}
