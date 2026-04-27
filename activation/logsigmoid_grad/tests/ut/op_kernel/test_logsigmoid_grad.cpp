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

extern "C" __global__ __aicore__ void log_sigmoid_grad(
    GM_ADDR grads, GM_ADDR features, GM_ADDR backprops, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct LogSigmoidGradTilingDataTest {
    uint64_t totalLength;
    uint64_t schMode;
};

class logsigmoid_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "logsigmoid_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "logsigmoid_grad TearDown" << endl;
    }
};

TEST_F(logsigmoid_grad_test, test_logsigmoid_grad_float32_0)
{
    system("rm -rf ./logsigmoid_grad_data/");
    system("cp -r ../../../../activation/logsigmoid_grad/tests/ut/op_kernel/logsigmoid_grad_data ./");
    system("chmod -R 755 ./logsigmoid_grad_data/");
    system("cd ./logsigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidGradTilingDataTest)));

    std::string fileName = "./logsigmoid_grad_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./logsigmoid_grad_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->schMode = 0;

    ICPU_RUN_KF(log_sigmoid_grad, blockDim, grads, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./logsigmoid_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./logsigmoid_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(logsigmoid_grad_test, test_logsigmoid_grad_float16_1)
{
    system("rm -rf ./logsigmoid_grad_data/");
    system("cp -r ../../../../activation/logsigmoid_grad/tests/ut/op_kernel/logsigmoid_grad_data ./");
    system("chmod -R 755 ./logsigmoid_grad_data/");
    system("cd ./logsigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidGradTilingDataTest)));

    std::string fileName = "./logsigmoid_grad_data/float16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./logsigmoid_grad_data/float16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->schMode = 0;

    ICPU_RUN_KF(log_sigmoid_grad, blockDim, grads, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./logsigmoid_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./logsigmoid_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(logsigmoid_grad_test, test_logsigmoid_grad_bf16_2)
{
    system("rm -rf ./logsigmoid_grad_data/");
    system("cp -r ../../../../activation/logsigmoid_grad/tests/ut/op_kernel/logsigmoid_grad_data ./");
    system("chmod -R 755 ./logsigmoid_grad_data/");
    system("cd ./logsigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidGradTilingDataTest)));

    std::string fileName = "./logsigmoid_grad_data/bfloat16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./logsigmoid_grad_data/bfloat16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->schMode = 0;

    ICPU_RUN_KF(log_sigmoid_grad, blockDim, grads, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./logsigmoid_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./logsigmoid_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(logsigmoid_grad_test, test_logsigmoid_grad_float32_large_3)
{
    system("rm -rf ./logsigmoid_grad_data/");
    system("cp -r ../../../../activation/logsigmoid_grad/tests/ut/op_kernel/logsigmoid_grad_data ./");
    system("chmod -R 755 ./logsigmoid_grad_data/");
    system("cd ./logsigmoid_grad_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSigmoidGradTilingDataTest)));

    std::string fileName = "./logsigmoid_grad_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./logsigmoid_grad_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->schMode = 0;

    ICPU_RUN_KF(log_sigmoid_grad, blockDim, grads, features, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./logsigmoid_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./logsigmoid_grad_data/ && python3 compare_data.py 'float32'");
}