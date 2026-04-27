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

extern "C" __global__ __aicore__ void elu_grad(
    GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct EleBaseTilingDataV2Test {
    uint32_t totalLength;
    uint32_t tileLength;
};

class elu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_grad TearDown" << endl;
    }
};

TEST_F(elu_grad_test, test_elu_grad_float32_0)
{
    system("rm -rf ./elu_grad_data/");
    system("cp -r ../../../../activation/elu_grad/tests/ut/op_kernel/elu_grad_data ./");
    system("chmod -R 755 ./elu_grad_data/");
    system("cd ./elu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./elu_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_data/float32_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(elu_grad, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(elu_grad_test, test_elu_grad_float16_1)
{
    system("rm -rf ./elu_grad_data/");
    system("cp -r ../../../../activation/elu_grad/tests/ut/op_kernel/elu_grad_data ./");
    system("chmod -R 755 ./elu_grad_data/");
    system("cd ./elu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./elu_grad_data/float16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_data/float16_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(elu_grad, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(elu_grad_test, test_elu_grad_bf16_2)
{
    system("rm -rf ./elu_grad_data/");
    system("cp -r ../../../../activation/elu_grad/tests/ut/op_kernel/elu_grad_data ./");
    system("chmod -R 755 ./elu_grad_data/");
    system("cd ./elu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./elu_grad_data/bfloat16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_data/bfloat16_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(elu_grad, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(elu_grad_test, test_elu_grad_float32_large_3)
{
    system("rm -rf ./elu_grad_data/");
    system("cp -r ../../../../activation/elu_grad/tests/ut/op_kernel/elu_grad_data ./");
    system("chmod -R 755 ./elu_grad_data/");
    system("cd ./elu_grad_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 256;
    uint32_t tileLength = 4096;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./elu_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_data/float32_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(elu_grad, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_data/ && python3 compare_data.py 'float32'");
}