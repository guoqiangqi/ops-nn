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

extern "C" __global__ __aicore__ void swish_grad(
    GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR grad_x, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct SwishGradTilingDataTest {
    uint64_t totalLength;
    uint64_t tileLength;
    float scale;
};

class swish_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "swish_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "swish_grad TearDown" << endl;
    }
};

TEST_F(swish_grad_test, test_swish_grad_float32_0)
{
    system("rm -rf ./swish_grad_data/");
    system("cp -r ../../../../activation/swish_grad/tests/ut/op_kernel/swish_grad_data ./");
    system("chmod -R 755 ./swish_grad_data/");
    system("cd ./swish_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR grad_x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishGradTilingDataTest)));

    std::string fileName = "./swish_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./swish_grad_data/float32_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->scale = 1.0f;

    ICPU_RUN_KF(swish_grad, blockDim, grad, x, y, grad_x, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(grad_x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(swish_grad_test, test_swish_grad_float16_1)
{
    system("rm -rf ./swish_grad_data/");
    system("cp -r ../../../../activation/swish_grad/tests/ut/op_kernel/swish_grad_data ./");
    system("chmod -R 755 ./swish_grad_data/");
    system("cd ./swish_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR grad_x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishGradTilingDataTest)));

    std::string fileName = "./swish_grad_data/float16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./swish_grad_data/float16_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->scale = 1.0f;

    ICPU_RUN_KF(swish_grad, blockDim, grad, x, y, grad_x, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(grad_x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(swish_grad_test, test_swish_grad_bf16_2)
{
    system("rm -rf ./swish_grad_data/");
    system("cp -r ../../../../activation/swish_grad/tests/ut/op_kernel/swish_grad_data ./");
    system("chmod -R 755 ./swish_grad_data/");
    system("cd ./swish_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR grad_x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishGradTilingDataTest)));

    std::string fileName = "./swish_grad_data/bfloat16_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./swish_grad_data/bfloat16_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;
    tilingDatafromBin->scale = 1.0f;

    ICPU_RUN_KF(swish_grad, blockDim, grad, x, y, grad_x, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(grad_x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(swish_grad_test, test_swish_grad_float32_large_3)
{
    system("rm -rf ./swish_grad_data/");
    system("cp -r ../../../../activation/swish_grad/tests/ut/op_kernel/swish_grad_data ./");
    system("chmod -R 755 ./swish_grad_data/");
    system("cd ./swish_grad_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR grad = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR grad_x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SwishGradTilingDataTest)));

    std::string fileName = "./swish_grad_data/float32_grad_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grad, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./swish_grad_data/float32_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SwishGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SwishGradTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;
    tilingDatafromBin->scale = 1.0f;

    ICPU_RUN_KF(swish_grad, blockDim, grad, x, y, grad_x, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./swish_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(grad_x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./swish_grad_data/ && python3 compare_data.py 'float32'");
}