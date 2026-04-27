/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

extern "C" __global__ __aicore__ void swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct SwishTilingDataTest {
    uint64_t totalLength;
    uint64_t tileLength;
};

class swish_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "swish SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "swish TearDown" << endl;
    }
};

TEST_F(swish_test, test_swish_float32_0)
{
    system("rm -rf ./swish_data/");
    system("cp -r ../../../../activation/swish/tests/ut/op_kernel/swish_data ./");
    system("chmod -R 755 ./swish_data/");
    system("cd ./swish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishTilingDataTest)));

    std::string fileName = "./swish_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(swish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_data/ && python3 compare_data.py 'float32'");
}

TEST_F(swish_test, test_swish_float16_1)
{
    system("rm -rf ./swish_data/");
    system("cp -r ../../../../activation/swish/tests/ut/op_kernel/swish_data ./");
    system("chmod -R 755 ./swish_data/");
    system("cd ./swish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishTilingDataTest)));

    std::string fileName = "./swish_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(swish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_data/ && python3 compare_data.py 'float16'");
}

TEST_F(swish_test, test_swish_bf16_2)
{
    system("rm -rf ./swish_data/");
    system("cp -r ../../../../activation/swish/tests/ut/op_kernel/swish_data ./");
    system("chmod -R 755 ./swish_data/");
    system("cd ./swish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishTilingDataTest)));

    std::string fileName = "./swish_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(swish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(swish_test, test_swish_float32_large_3)
{
    system("rm -rf ./swish_data/");
    system("cp -r ../../../../activation/swish/tests/ut/op_kernel/swish_data ./");
    system("chmod -R 755 ./swish_data/");
    system("cd ./swish_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishTilingDataTest)));

    std::string fileName = "./swish_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;

    ICPU_RUN_KF(swish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_data/ && python3 compare_data.py 'float32'");
}