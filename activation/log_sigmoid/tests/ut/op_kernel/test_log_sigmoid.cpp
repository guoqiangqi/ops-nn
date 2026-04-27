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

extern "C" __global__ __aicore__ void log_sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct LogSigmoidTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
};

class log_sigmoid_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "log_sigmoid SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "log_sigmoid TearDown" << endl;
    }
};

TEST_F(log_sigmoid_test, test_log_sigmoid_float32_0)
{
    system("rm -rf ./log_sigmoid_data/");
    system("cp -r ../../../../activation/log_sigmoid/tests/ut/op_kernel/log_sigmoid_data ./");
    system("chmod -R 755 ./log_sigmoid_data/");
    system("cd ./log_sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidTilingDataTest)));

    std::string fileName = "./log_sigmoid_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(log_sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_sigmoid_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_sigmoid_data/ && python3 compare_data.py 'float32'");
}

TEST_F(log_sigmoid_test, test_log_sigmoid_float16_1)
{
    system("rm -rf ./log_sigmoid_data/");
    system("cp -r ../../../../activation/log_sigmoid/tests/ut/op_kernel/log_sigmoid_data ./");
    system("chmod -R 755 ./log_sigmoid_data/");
    system("cd ./log_sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidTilingDataTest)));

    std::string fileName = "./log_sigmoid_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(log_sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_sigmoid_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_sigmoid_data/ && python3 compare_data.py 'float16'");
}

TEST_F(log_sigmoid_test, test_log_sigmoid_bf16_2)
{
    system("rm -rf ./log_sigmoid_data/");
    system("cp -r ../../../../activation/log_sigmoid/tests/ut/op_kernel/log_sigmoid_data ./");
    system("chmod -R 755 ./log_sigmoid_data/");
    system("cd ./log_sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidTilingDataTest)));

    std::string fileName = "./log_sigmoid_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(log_sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_sigmoid_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_sigmoid_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(log_sigmoid_test, test_log_sigmoid_float32_large_3)
{
    system("rm -rf ./log_sigmoid_data/");
    system("cp -r ../../../../activation/log_sigmoid/tests/ut/op_kernel/log_sigmoid_data ./");
    system("chmod -R 755 ./log_sigmoid_data/");
    system("cd ./log_sigmoid_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 256;
    uint32_t tileLength = 4096;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidTilingDataTest)));

    std::string fileName = "./log_sigmoid_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(log_sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_sigmoid_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_sigmoid_data/ && python3 compare_data.py 'float32'");
}