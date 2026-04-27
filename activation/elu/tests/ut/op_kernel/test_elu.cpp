/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "elu_tiling_def.h"
#include <iostream>
#include <vector>

extern "C" __global__ __aicore__ void elu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace EluNs;

class elu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu TearDown" << endl;
    }
};

TEST_F(elu_test, test_elu_float_0)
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
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingData)));

    size_t tilingDataSize = sizeof(EluTilingData);

    std::string fileName = "./elu_data/float32_input_elu.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->alpha = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float32_output_elu.bin";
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

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingData)));

    size_t tilingDataSize = sizeof(EluTilingData);

    std::string fileName = "./elu_data/float16_input_elu.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->alpha = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float16_output_elu.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float16'");
}

TEST_F(elu_test, test_elu_bfloat16_2)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingData)));

    size_t tilingDataSize = sizeof(EluTilingData);

    std::string fileName = "./elu_data/bfloat16_input_elu.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->alpha = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/bfloat16_output_elu.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(elu_test, test_elu_large_shape_3)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(128, 128)' '(128, 128)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 128;
    uint32_t tileLength = 1024;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingData)));

    size_t tilingDataSize = sizeof(EluTilingData);

    std::string fileName = "./elu_data/float32_input_elu.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->alpha = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float32_output_elu.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(elu_test, test_elu_special_params_4)
{
    system("rm -rf ./elu_data/");
    system("cp -r ../../../../activation/elu/tests/ut/op_kernel/elu_data ./");
    system("chmod -R 755 ./elu_data/");
    system("cd ./elu_data/ && python3 gen_data.py '(4, 4)' '(4, 4)' 'float32' 0.5 2.0 0.8");

    uint32_t blockDim = 8;
    uint32_t totalLength = 16;
    uint32_t tileLength = 16;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluTilingData)));

    size_t tilingDataSize = sizeof(EluTilingData);

    std::string fileName = "./elu_data/float32_input_elu.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);
    tilingDatafromBin->baseTiling.totalLength = totalLength;
    tilingDatafromBin->baseTiling.tileLength = tileLength;
    tilingDatafromBin->alpha = 0.5;
    tilingDatafromBin->scale = 2.0;
    tilingDatafromBin->inputScale = 0.8;

    ICPU_RUN_KF(elu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_data/float32_output_elu.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_data/ && python3 compare_data.py 'float32'");
}