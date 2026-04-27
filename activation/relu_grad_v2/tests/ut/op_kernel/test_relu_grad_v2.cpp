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

extern "C" __global__ __aicore__ void relu_grad_v2(
    GM_ADDR gradients, GM_ADDR mask, GM_ADDR backprops, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct ReluGradV2TilingDataTest {
    uint64_t totalLength;
    uint64_t tileLength;
};

class relu_grad_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_grad_v2 SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_grad_v2 TearDown" << endl;
    }
};

TEST_F(relu_grad_v2_test, test_relu_grad_v2_float32_0)
{
    system("rm -rf ./relu_grad_v2_data/");
    system("cp -r ../../../../activation/relu_grad_v2/tests/ut/op_kernel/relu_grad_v2_data ./");
    system("chmod -R 755 ./relu_grad_v2_data/");
    system("cd ./relu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR mask = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(uint8_t)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluGradV2TilingDataTest)));

    std::string fileName = "./relu_grad_v2_data/float32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./relu_grad_v2_data/float32_mask_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(mask, 1, totalLength * sizeof(uint8_t), fp);
    fclose(fp);

    ReluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<ReluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu_grad_v2, blockDim, gradients, mask, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_grad_v2_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_grad_v2_data/ && python3 compare_data.py 'float32'");
}

TEST_F(relu_grad_v2_test, test_relu_grad_v2_float16_1)
{
    system("rm -rf ./relu_grad_v2_data/");
    system("cp -r ../../../../activation/relu_grad_v2/tests/ut/op_kernel/relu_grad_v2_data ./");
    system("chmod -R 755 ./relu_grad_v2_data/");
    system("cd ./relu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR mask = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(uint8_t)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluGradV2TilingDataTest)));

    std::string fileName = "./relu_grad_v2_data/float16_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./relu_grad_v2_data/float16_mask_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(mask, 1, totalLength * sizeof(uint8_t), fp);
    fclose(fp);

    ReluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<ReluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu_grad_v2, blockDim, gradients, mask, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_grad_v2_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_grad_v2_data/ && python3 compare_data.py 'float16'");
}

TEST_F(relu_grad_v2_test, test_relu_grad_v2_bf16_2)
{
    system("rm -rf ./relu_grad_v2_data/");
    system("cp -r ../../../../activation/relu_grad_v2/tests/ut/op_kernel/relu_grad_v2_data ./");
    system("chmod -R 755 ./relu_grad_v2_data/");
    system("cd ./relu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR mask = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(uint8_t)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluGradV2TilingDataTest)));

    std::string fileName = "./relu_grad_v2_data/bfloat16_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./relu_grad_v2_data/bfloat16_mask_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(mask, 1, totalLength * sizeof(uint8_t), fp);
    fclose(fp);

    ReluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<ReluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu_grad_v2, blockDim, gradients, mask, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_grad_v2_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_grad_v2_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(relu_grad_v2_test, test_relu_grad_v2_int32_3)
{
    system("rm -rf ./relu_grad_v2_data/");
    system("cp -r ../../../../activation/relu_grad_v2/tests/ut/op_kernel/relu_grad_v2_data ./");
    system("chmod -R 755 ./relu_grad_v2_data/");
    system("cd ./relu_grad_v2_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'int32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(int32_t)));
    GM_ADDR mask = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(uint8_t)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(int32_t)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluGradV2TilingDataTest)));

    std::string fileName = "./relu_grad_v2_data/int32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(gradients, 1, totalLength * sizeof(int32_t), fp);
    fclose(fp);

    fileName = "./relu_grad_v2_data/int32_mask_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(mask, 1, totalLength * sizeof(uint8_t), fp);
    fclose(fp);

    ReluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<ReluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = totalLength;

    ICPU_RUN_KF(relu_grad_v2, blockDim, gradients, mask, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_grad_v2_data/int32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(int32_t), fp);
    fclose(fp);

    system("cd ./relu_grad_v2_data/ && python3 compare_data.py 'int32'");
}

TEST_F(relu_grad_v2_test, test_relu_grad_v2_float32_large_4)
{
    system("rm -rf ./relu_grad_v2_data/");
    system("cp -r ../../../../activation/relu_grad_v2/tests/ut/op_kernel/relu_grad_v2_data ./");
    system("chmod -R 755 ./relu_grad_v2_data/");
    system("cd ./relu_grad_v2_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 128 * 256;

    GM_ADDR gradients = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR mask = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(uint8_t)));
    GM_ADDR backprops = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(ReluGradV2TilingDataTest)));

    std::string fileName = "./relu_grad_v2_data/float32_gradients_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(gradients, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./relu_grad_v2_data/float32_mask_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(mask, 1, totalLength * sizeof(uint8_t), fp);
    fclose(fp);

    ReluGradV2TilingDataTest* tilingDatafromBin = reinterpret_cast<ReluGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;

    ICPU_RUN_KF(relu_grad_v2, blockDim, gradients, mask, backprops, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./relu_grad_v2_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(backprops, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./relu_grad_v2_data/ && python3 compare_data.py 'float32'");
}