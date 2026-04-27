/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "kernel_operator.h"
#undef private
#undef protected
#include <iostream>
#include <vector>

extern "C" __global__ __aicore__ void leaky_relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct LeakyReluTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
    float negativeSlope;
};

class leaky_relu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "leaky_relu SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "leaky_relu TearDown" << endl;
    }
};

TEST_F(leaky_relu_test, test_leaky_relu_float32_0)
{
    system("rm -rf ./leaky_relu_data/");
    system("cp -r ../../../../activation/leaky_relu/tests/ut/op_kernel/leaky_relu_data ./");
    system("chmod -R 755 ./leaky_relu_data/");
    system("cd ./leaky_relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluTilingDataTest)));

    std::string fileName = "./leaky_relu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(leaky_relu_test, test_leaky_relu_float16_1)
{
    system("rm -rf ./leaky_relu_data/");
    system("cp -r ../../../../activation/leaky_relu/tests/ut/op_kernel/leaky_relu_data ./");
    system("chmod -R 755 ./leaky_relu_data/");
    system("cd ./leaky_relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluTilingDataTest)));

    std::string fileName = "./leaky_relu_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_data/ && python3 compare_data.py 'float16'");
}

TEST_F(leaky_relu_test, test_leaky_relu_bf16_2)
{
    system("rm -rf ./leaky_relu_data/");
    system("cp -r ../../../../activation/leaky_relu/tests/ut/op_kernel/leaky_relu_data ./");
    system("chmod -R 755 ./leaky_relu_data/");
    system("cd ./leaky_relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluTilingDataTest)));

    std::string fileName = "./leaky_relu_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(leaky_relu_test, test_leaky_relu_float32_negative_slope_3)
{
    system("rm -rf ./leaky_relu_data/");
    system("cp -r ../../../../activation/leaky_relu/tests/ut/op_kernel/leaky_relu_data ./");
    system("chmod -R 755 ./leaky_relu_data/");
    system("cd ./leaky_relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32' '0.2'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;
    float negative_slope = 0.2f;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluTilingDataTest)));

    std::string fileName = "./leaky_relu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(leaky_relu_test, test_leaky_relu_float32_large_4)
{
    system("rm -rf ./leaky_relu_data/");
    system("cp -r ../../../../activation/leaky_relu/tests/ut/op_kernel/leaky_relu_data ./");
    system("chmod -R 755 ./leaky_relu_data/");
    system("cd ./leaky_relu_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 256;
    uint32_t tileLength = 4096;
    float negative_slope = 0.01f;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluTilingDataTest)));

    std::string fileName = "./leaky_relu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_data/ && python3 compare_data.py 'float32'");
}