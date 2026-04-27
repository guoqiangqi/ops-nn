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

extern "C" __global__ __aicore__ void log_softmax_grad(
    GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct LogSoftmaxGradTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
    int32_t axis;
};

class log_softmax_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "log_softmax_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "log_softmax_grad TearDown" << endl;
    }
};

TEST_F(log_softmax_grad_test, test_log_softmax_grad_float32_0)
{
    system("rm -rf ./log_softmax_grad_data/");
    system("cp -r ../../../../activation/log_softmax_grad/tests/ut/op_kernel/log_softmax_grad_data ./");
    system("chmod -R 755 ./log_softmax_grad_data/");
    system("cd ./log_softmax_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSoftmaxGradTilingDataTest)));

    std::string fileName = "./log_softmax_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./log_softmax_grad_data/float32_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSoftmaxGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSoftmaxGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->axis = -1;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(log_softmax_grad, blockDim, grad, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_softmax_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_softmax_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(log_softmax_grad_test, test_log_softmax_grad_float16_1)
{
    system("rm -rf ./log_softmax_grad_data/");
    system("cp -r ../../../../activation/log_softmax_grad/tests/ut/op_kernel/log_softmax_grad_data ./");
    system("chmod -R 755 ./log_softmax_grad_data/");
    system("cd ./log_softmax_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSoftmaxGradTilingDataTest)));

    std::string fileName = "./log_softmax_grad_data/float16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./log_softmax_grad_data/float16_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSoftmaxGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSoftmaxGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->axis = -1;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(log_softmax_grad, blockDim, grad, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_softmax_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_softmax_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(log_softmax_grad_test, test_log_softmax_grad_bf16_2)
{
    system("rm -rf ./log_softmax_grad_data/");
    system("cp -r ../../../../activation/log_softmax_grad/tests/ut/op_kernel/log_softmax_grad_data ./");
    system("chmod -R 755 ./log_softmax_grad_data/");
    system("cd ./log_softmax_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSoftmaxGradTilingDataTest)));

    std::string fileName = "./log_softmax_grad_data/bfloat16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./log_softmax_grad_data/bfloat16_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSoftmaxGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSoftmaxGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->axis = -1;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(log_softmax_grad, blockDim, grad, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_softmax_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_softmax_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(log_softmax_grad_test, test_log_softmax_grad_float32_large_3)
{
    system("rm -rf ./log_softmax_grad_data/");
    system("cp -r ../../../../activation/log_softmax_grad/tests/ut/op_kernel/log_softmax_grad_data ./");
    system("chmod -R 755 ./log_softmax_grad_data/");
    system("cd ./log_softmax_grad_data/ && python3 gen_data.py '(32, 64)' '(32, 64)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 32 * 64;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(LogSoftmaxGradTilingDataTest)));

    std::string fileName = "./log_softmax_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./log_softmax_grad_data/float32_output_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    LogSoftmaxGradTilingDataTest* tilingDatafromBin = reinterpret_cast<LogSoftmaxGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;
    tilingDatafromBin->axis = -1;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(log_softmax_grad, blockDim, grad, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./log_softmax_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./log_softmax_grad_data/ && python3 compare_data.py 'float32'");
}