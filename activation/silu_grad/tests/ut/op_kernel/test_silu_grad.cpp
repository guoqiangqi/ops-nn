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

extern "C" __global__ __aicore__ void silu_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

constexpr int64_t SILU_GRAD_MAX_DIM_SIZE = 8;

struct SiluGradTilingDataTest {
    int64_t blockFormer;
    int64_t ubFormer;
    int64_t ubOuter;
    int64_t ubTail;
    int64_t blockTail;
    int64_t shapeLen;
    int64_t ubSplitAxis;
    int64_t dimProductBeforeUbInner;
    int64_t elemNum;
    int64_t input0Dims[SILU_GRAD_MAX_DIM_SIZE];
    int64_t input1Dims[SILU_GRAD_MAX_DIM_SIZE];
    int64_t outputDims[SILU_GRAD_MAX_DIM_SIZE];
    int64_t input0Strides[SILU_GRAD_MAX_DIM_SIZE];
    int64_t input1Strides[SILU_GRAD_MAX_DIM_SIZE];
    int64_t outputStrides[SILU_GRAD_MAX_DIM_SIZE];
};

class silu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "silu_grad SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "silu_grad TearDown" << endl;
    }
};

TEST_F(silu_grad_test, test_silu_grad_float32_0)
{
    system("rm -rf ./silu_grad_data/");
    system("cp -r ../../../../activation/silu_grad/tests/ut/op_kernel/silu_grad_data ./");
    system("chmod -R 755 ./silu_grad_data/");
    system("cd ./silu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR dy = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SiluGradTilingDataTest)));

    std::string fileName = "./silu_grad_data/float32_dy_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(dy, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./silu_grad_data/float32_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SiluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SiluGradTilingDataTest*>(tiling);
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubOuter = 1;
    tilingDatafromBin->ubTail = totalLength;
    tilingDatafromBin->blockTail = 1;
    tilingDatafromBin->shapeLen = 1;
    tilingDatafromBin->ubSplitAxis = 0;
    tilingDatafromBin->dimProductBeforeUbInner = 1;
    tilingDatafromBin->elemNum = totalLength;
    tilingDatafromBin->input0Dims[0] = totalLength;
    tilingDatafromBin->input1Dims[0] = totalLength;
    tilingDatafromBin->outputDims[0] = totalLength;
    tilingDatafromBin->input0Strides[0] = 1;
    tilingDatafromBin->input1Strides[0] = 1;
    tilingDatafromBin->outputStrides[0] = 1;

    ICPU_RUN_KF(silu_grad, blockDim, dy, x, dx, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./silu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./silu_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(silu_grad_test, test_silu_grad_float16_1)
{
    system("rm -rf ./silu_grad_data/");
    system("cp -r ../../../../activation/silu_grad/tests/ut/op_kernel/silu_grad_data ./");
    system("chmod -R 755 ./silu_grad_data/");
    system("cd ./silu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR dy = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SiluGradTilingDataTest)));

    std::string fileName = "./silu_grad_data/float16_dy_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(dy, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./silu_grad_data/float16_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SiluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SiluGradTilingDataTest*>(tiling);
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubOuter = 1;
    tilingDatafromBin->ubTail = totalLength;
    tilingDatafromBin->blockTail = 1;
    tilingDatafromBin->shapeLen = 1;
    tilingDatafromBin->ubSplitAxis = 0;
    tilingDatafromBin->dimProductBeforeUbInner = 1;
    tilingDatafromBin->elemNum = totalLength;
    tilingDatafromBin->input0Dims[0] = totalLength;
    tilingDatafromBin->input1Dims[0] = totalLength;
    tilingDatafromBin->outputDims[0] = totalLength;
    tilingDatafromBin->input0Strides[0] = 1;
    tilingDatafromBin->input1Strides[0] = 1;
    tilingDatafromBin->outputStrides[0] = 1;

    ICPU_RUN_KF(silu_grad, blockDim, dy, x, dx, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./silu_grad_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./silu_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(silu_grad_test, test_silu_grad_bf16_2)
{
    system("rm -rf ./silu_grad_data/");
    system("cp -r ../../../../activation/silu_grad/tests/ut/op_kernel/silu_grad_data ./");
    system("chmod -R 755 ./silu_grad_data/");
    system("cd ./silu_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR dy = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SiluGradTilingDataTest)));

    std::string fileName = "./silu_grad_data/bfloat16_dy_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(dy, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./silu_grad_data/bfloat16_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SiluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SiluGradTilingDataTest*>(tiling);
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubOuter = 1;
    tilingDatafromBin->ubTail = totalLength;
    tilingDatafromBin->blockTail = 1;
    tilingDatafromBin->shapeLen = 1;
    tilingDatafromBin->ubSplitAxis = 0;
    tilingDatafromBin->dimProductBeforeUbInner = 1;
    tilingDatafromBin->elemNum = totalLength;
    tilingDatafromBin->input0Dims[0] = totalLength;
    tilingDatafromBin->input1Dims[0] = totalLength;
    tilingDatafromBin->outputDims[0] = totalLength;
    tilingDatafromBin->input0Strides[0] = 1;
    tilingDatafromBin->input1Strides[0] = 1;
    tilingDatafromBin->outputStrides[0] = 1;

    ICPU_RUN_KF(silu_grad, blockDim, dy, x, dx, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./silu_grad_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./silu_grad_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(silu_grad_test, test_silu_grad_float32_large_3)
{
    system("rm -rf ./silu_grad_data/");
    system("cp -r ../../../../activation/silu_grad/tests/ut/op_kernel/silu_grad_data ./");
    system("chmod -R 755 ./silu_grad_data/");
    system("cd ./silu_grad_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    int64_t totalLength = 128 * 256;

    GM_ADDR dy = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SiluGradTilingDataTest)));

    std::string fileName = "./silu_grad_data/float32_dy_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(dy, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./silu_grad_data/float32_x_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SiluGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SiluGradTilingDataTest*>(tiling);
    tilingDatafromBin->blockFormer = 4096;
    tilingDatafromBin->ubFormer = 4096;
    tilingDatafromBin->ubOuter = 32;
    tilingDatafromBin->ubTail = 4096;
    tilingDatafromBin->blockTail = 32;
    tilingDatafromBin->shapeLen = 1;
    tilingDatafromBin->ubSplitAxis = 0;
    tilingDatafromBin->dimProductBeforeUbInner = 1;
    tilingDatafromBin->elemNum = totalLength;
    tilingDatafromBin->input0Dims[0] = totalLength;
    tilingDatafromBin->input1Dims[0] = totalLength;
    tilingDatafromBin->outputDims[0] = totalLength;
    tilingDatafromBin->input0Strides[0] = 1;
    tilingDatafromBin->input1Strides[0] = 1;
    tilingDatafromBin->outputStrides[0] = 1;

    ICPU_RUN_KF(silu_grad, blockDim, dy, x, dx, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./silu_grad_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./silu_grad_data/ && python3 compare_data.py 'float32'");
}