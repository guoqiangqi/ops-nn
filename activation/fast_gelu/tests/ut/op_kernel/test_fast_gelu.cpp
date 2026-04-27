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
#include <iostream>
#include <vector>

extern "C" __global__ __aicore__ void fast_gelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct EleBaseTilingDataV2Test {
    uint32_t totalLength;
    uint32_t tileLength;
};

class fast_gelu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "fast_gelu SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "fast_gelu TearDown" << endl;
    }
};

TEST_F(fast_gelu_test, test_fast_gelu_float_0)
{
    system("rm -rf ./fast_gelu_data/");
    system("cp -r ../../../../activation/fast_gelu/tests/ut/op_kernel/fast_gelu_data ./");
    system("chmod -R 755 ./fast_gelu_data/");
    system("cd ./fast_gelu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./fast_gelu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(fast_gelu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./fast_gelu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./fast_gelu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(fast_gelu_test, test_fast_gelu_float16_1)
{
    system("rm -rf ./fast_gelu_data/");
    system("cp -r ../../../../activation/fast_gelu/tests/ut/op_kernel/fast_gelu_data ./");
    system("chmod -R 755 ./fast_gelu_data/");
    system("cd ./fast_gelu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(EleBaseTilingDataV2Test)));

    std::string fileName = "./fast_gelu_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(fast_gelu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./fast_gelu_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    if (fp == nullptr) {
        cout << "Failed to open output file: " << fileName << endl;
        return;
    }
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./fast_gelu_data/ && python3 compare_data.py 'float16'");
}