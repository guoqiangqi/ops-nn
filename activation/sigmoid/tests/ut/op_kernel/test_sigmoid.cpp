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

extern "C" __global__ __aicore__ void sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct SigmoidTilingDataTest {
    int64_t dim0;
    int64_t blockFormer;
    int64_t ubFormer;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t elemNum;
};

class sigmoid_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sigmoid SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sigmoid TearDown" << endl;
    }
};

TEST_F(sigmoid_test, test_sigmoid_float32_0)
{
    system("rm -rf ./sigmoid_data/");
    system("cp -r ../../../../activation/sigmoid/tests/ut/op_kernel/sigmoid_data ./");
    system("chmod -R 755 ./sigmoid_data/");
    system("cd ./sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SigmoidTilingDataTest)));

    std::string fileName = "./sigmoid_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->dim0 = totalLength;
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = totalLength;
    tilingDatafromBin->ubTailOfTailBlock = totalLength;
    tilingDatafromBin->elemNum = totalLength;

    ICPU_RUN_KF(sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./sigmoid_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./sigmoid_data/ && python3 compare_data.py 'float32'");
}

TEST_F(sigmoid_test, test_sigmoid_float16_1)
{
    system("rm -rf ./sigmoid_data/");
    system("cp -r ../../../../activation/sigmoid/tests/ut/op_kernel/sigmoid_data ./");
    system("chmod -R 755 ./sigmoid_data/");
    system("cd ./sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SigmoidTilingDataTest)));

    std::string fileName = "./sigmoid_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->dim0 = totalLength;
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = totalLength;
    tilingDatafromBin->ubTailOfTailBlock = totalLength;
    tilingDatafromBin->elemNum = totalLength;

    ICPU_RUN_KF(sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./sigmoid_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./sigmoid_data/ && python3 compare_data.py 'float16'");
}

TEST_F(sigmoid_test, test_sigmoid_bf16_2)
{
    system("rm -rf ./sigmoid_data/");
    system("cp -r ../../../../activation/sigmoid/tests/ut/op_kernel/sigmoid_data ./");
    system("chmod -R 755 ./sigmoid_data/");
    system("cd ./sigmoid_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    int64_t totalLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SigmoidTilingDataTest)));

    std::string fileName = "./sigmoid_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->dim0 = totalLength;
    tilingDatafromBin->blockFormer = totalLength;
    tilingDatafromBin->ubFormer = totalLength;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = totalLength;
    tilingDatafromBin->ubTailOfTailBlock = totalLength;
    tilingDatafromBin->elemNum = totalLength;

    ICPU_RUN_KF(sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./sigmoid_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./sigmoid_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(sigmoid_test, test_sigmoid_float32_large_3)
{
    system("rm -rf ./sigmoid_data/");
    system("cp -r ../../../../activation/sigmoid/tests/ut/op_kernel/sigmoid_data ./");
    system("chmod -R 755 ./sigmoid_data/");
    system("cd ./sigmoid_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    int64_t totalLength = 128 * 256;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SigmoidTilingDataTest)));

    std::string fileName = "./sigmoid_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SigmoidTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidTilingDataTest*>(tiling);
    tilingDatafromBin->dim0 = totalLength;
    tilingDatafromBin->blockFormer = 4096;
    tilingDatafromBin->ubFormer = 4096;
    tilingDatafromBin->ubLoopOfFormerBlock = 32;
    tilingDatafromBin->ubLoopOfTailBlock = 32;
    tilingDatafromBin->ubTailOfFormerBlock = 4096;
    tilingDatafromBin->ubTailOfTailBlock = 4096;
    tilingDatafromBin->elemNum = totalLength;

    ICPU_RUN_KF(sigmoid, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./sigmoid_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./sigmoid_data/ && python3 compare_data.py 'float32'");
}