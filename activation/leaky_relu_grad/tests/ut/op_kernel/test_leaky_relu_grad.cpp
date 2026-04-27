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

extern "C" __global__ __aicore__ void leaky_relu_grad(
    GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct LeakyReluGradTilingDataTest {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    float negativeSlope;
};

class leaky_relu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "leaky_relu_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "leaky_relu_grad TearDown" << endl;
    }
};

TEST_F(leaky_relu_grad_test, test_leaky_relu_grad_float32_0)
{
    system("rm -rf ./leaky_relu_grad_data/");
    system("cp -r ../../../../activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data ./");
    system("chmod -R 755 ./leaky_relu_grad_data/");
    system("cd ./leaky_relu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluGradTilingDataTest)));

    std::string fileName = "./leaky_relu_grad_data/float32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./leaky_relu_grad_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluGradTilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu_grad, blockDim, gradients, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(leaky_relu_grad_test, test_leaky_relu_grad_float16_1)
{
    system("rm -rf ./leaky_relu_grad_data/");
    system("cp -r ../../../../activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data ./");
    system("chmod -R 755 ./leaky_relu_grad_data/");
    system("cd ./leaky_relu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluGradTilingDataTest)));

    std::string fileName = "./leaky_relu_grad_data/float16_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./leaky_relu_grad_data/float16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluGradTilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu_grad, blockDim, gradients, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(leaky_relu_grad_test, test_leaky_relu_grad_bf16_2)
{
    system("rm -rf ./leaky_relu_grad_data/");
    system("cp -r ../../../../activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data ./");
    system("chmod -R 755 ./leaky_relu_grad_data/");
    system("cd ./leaky_relu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    float negative_slope = 0.01f;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluGradTilingDataTest)));

    std::string fileName = "./leaky_relu_grad_data/bfloat16_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./leaky_relu_grad_data/bfloat16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluGradTilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu_grad, blockDim, gradients, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(leaky_relu_grad_test, test_leaky_relu_grad_float32_negative_slope_3)
{
    system("rm -rf ./leaky_relu_grad_data/");
    system("cp -r ../../../../activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data ./");
    system("chmod -R 755 ./leaky_relu_grad_data/");
    system("cd ./leaky_relu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32' '0.2'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    float negative_slope = 0.2f;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluGradTilingDataTest)));

    std::string fileName = "./leaky_relu_grad_data/float32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./leaky_relu_grad_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluGradTilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu_grad, blockDim, gradients, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(leaky_relu_grad_test, test_leaky_relu_grad_float32_large_4)
{
    system("rm -rf ./leaky_relu_grad_data/");
    system("cp -r ../../../../activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data ./");
    system("chmod -R 755 ./leaky_relu_grad_data/");
    system("cd ./leaky_relu_grad_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 256;
    float negative_slope = 0.01f;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LeakyReluGradTilingDataTest)));

    std::string fileName = "./leaky_relu_grad_data/float32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./leaky_relu_grad_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LeakyReluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LeakyReluGradTilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = 4096;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negativeSlope = negative_slope;

    ICPU_RUN_KF(leaky_relu_grad, blockDim, gradients, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./leaky_relu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./leaky_relu_grad_data/ && python3 compare_data.py 'float32'");
}