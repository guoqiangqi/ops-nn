/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "tikicpulib.h"
#include "elu_grad_v2_tiling_def.h"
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

extern "C" __global__ __aicore__ void elu_grad_v2(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct EluGradV2TilingDataTest {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    float negcoef;
    float scale;
    float inputScale;
    uint32_t alignHolder;
};

class elu_grad_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad_v2 SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_grad_v2 TearDown" << endl;
    }
};

TEST_F(elu_grad_v2_test, test_elu_grad_v2_float32_0)
{
    system("rm -rf ./elu_grad_v2_data/");
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluGradV2TilingDataTest)));

    std::string fileName = "./elu_grad_v2_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_v2_data/float32_activations_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<EluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;
    tilingDatafromBin->alignHolder = 0;

    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_v2_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_v2_data/ && python3 compare_data.py 'float32'");
}

TEST_F(elu_grad_v2_test, test_elu_grad_v2_float16_1)
{
    system("rm -rf ./elu_grad_v2_data/");
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluGradV2TilingDataTest)));

    std::string fileName = "./elu_grad_v2_data/float16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_v2_data/float16_activations_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<EluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;
    tilingDatafromBin->alignHolder = 0;

    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_v2_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_v2_data/ && python3 compare_data.py 'float16'");
}

TEST_F(elu_grad_v2_test, test_elu_grad_v2_bfloat16_2)
{
    system("rm -rf ./elu_grad_v2_data/");
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluGradV2TilingDataTest)));

    std::string fileName = "./elu_grad_v2_data/bfloat16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_v2_data/bfloat16_activations_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<EluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = totalLength;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;
    tilingDatafromBin->alignHolder = 0;

    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_v2_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_v2_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(elu_grad_v2_test, test_elu_grad_v2_float32_large_3)
{
    system("rm -rf ./elu_grad_v2_data/");
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR activations = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EluGradV2TilingDataTest)));

    std::string fileName = "./elu_grad_v2_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./elu_grad_v2_data/float32_activations_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(activations, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<EluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->smallCoreDataNum = totalLength;
    tilingDatafromBin->bigCoreDataNum = totalLength;
    tilingDatafromBin->tileDataNum = 4096;
    tilingDatafromBin->smallTailDataNum = 0;
    tilingDatafromBin->bigTailDataNum = 0;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;
    tilingDatafromBin->alignHolder = 0;

    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./elu_grad_v2_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./elu_grad_v2_data/ && python3 compare_data.py 'float32'");
}
