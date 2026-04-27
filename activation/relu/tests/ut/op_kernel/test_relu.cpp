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

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct ReluTilingDataTest {
    uint64_t totalLength;
    uint64_t tileLength;
};

class relu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu TearDown" << endl;
    }
};

TEST_F(relu_test, test_relu_float32_0)
{
    system("rm -rf ./relu_data/");
    system("cp -r ../../../../activation/relu/tests/ut/op_kernel/relu_data ./");
    system("chmod -R 755 ./relu_data/");
    system("cd ./relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluTilingDataTest)));

    std::string fileName = "./relu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    ReluTilingDataTest* tilingDatafromBin = reinterpret_cast<ReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_data/ && python3 compare_data.py 'float32'");
}

TEST_F(relu_test, test_relu_float16_1)
{
    system("rm -rf ./relu_data/");
    system("cp -r ../../../../activation/relu/tests/ut/op_kernel/relu_data ./");
    system("chmod -R 755 ./relu_data/");
    system("cd ./relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluTilingDataTest)));

    std::string fileName = "./relu_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    ReluTilingDataTest* tilingDatafromBin = reinterpret_cast<ReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_data/ && python3 compare_data.py 'float16'");
}

TEST_F(relu_test, test_relu_bf16_2)
{
    system("rm -rf ./relu_data/");
    system("cp -r ../../../../activation/relu/tests/ut/op_kernel/relu_data ./");
    system("chmod -R 755 ./relu_data/");
    system("cd ./relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluTilingDataTest)));

    std::string fileName = "./relu_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    ReluTilingDataTest* tilingDatafromBin = reinterpret_cast<ReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(relu_test, test_relu_int32_3)
{
    system("rm -rf ./relu_data/");
    system("cp -r ../../../../activation/relu/tests/ut/op_kernel/relu_data ./");
    system("chmod -R 755 ./relu_data/");
    system("cd ./relu_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'int32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(int32_t)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(int32_t)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluTilingDataTest)));

    std::string fileName = "./relu_data/int32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(int32_t), fp);
    fclose(fp);

    ReluTilingDataTest* tilingDatafromBin = reinterpret_cast<ReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_data/int32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(int32_t), fp);
    fclose(fp);

    system("cd ./relu_data/ && python3 compare_data.py 'int32'");
}

TEST_F(relu_test, test_relu_float32_large_4)
{
    system("rm -rf ./relu_data/");
    system("cp -r ../../../../activation/relu/tests/ut/op_kernel/relu_data ./");
    system("chmod -R 755 ./relu_data/");
    system("cd ./relu_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluTilingDataTest)));

    std::string fileName = "./relu_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    ReluTilingDataTest* tilingDatafromBin = reinterpret_cast<ReluTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;

    ICPU_RUN_KF(relu, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_data/ && python3 compare_data.py 'float32'");
}