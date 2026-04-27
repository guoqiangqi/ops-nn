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

extern "C" __global__ __aicore__ void mish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct MishTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
};

class mish_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "mish SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "mish TearDown" << endl;
    }
};

TEST_F(mish_test, test_mish_float32_0)
{
    system("rm -rf ./mish_data/");
    system("cp -r ../../../../activation/mish/tests/ut/op_kernel/mish_data ./");
    system("chmod -R 755 ./mish_data/");
    system("cd ./mish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(MishTilingDataTest)));

    std::string fileName = "./mish_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    MishTilingDataTest* tilingDatafromBin = reinterpret_cast<MishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(mish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./mish_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./mish_data/ && python3 compare_data.py 'float32'");
}

TEST_F(mish_test, test_mish_float16_1)
{
    system("rm -rf ./mish_data/");
    system("cp -r ../../../../activation/mish/tests/ut/op_kernel/mish_data ./");
    system("chmod -R 755 ./mish_data/");
    system("cd ./mish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(MishTilingDataTest)));

    std::string fileName = "./mish_data/float16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    MishTilingDataTest* tilingDatafromBin = reinterpret_cast<MishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(mish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./mish_data/float16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./mish_data/ && python3 compare_data.py 'float16'");
}

TEST_F(mish_test, test_mish_bf16_2)
{
    system("rm -rf ./mish_data/");
    system("cp -r ../../../../activation/mish/tests/ut/op_kernel/mish_data ./");
    system("chmod -R 755 ./mish_data/");
    system("cd ./mish_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 8;
    uint32_t tileLength = 8;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(MishTilingDataTest)));

    std::string fileName = "./mish_data/bfloat16_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    MishTilingDataTest* tilingDatafromBin = reinterpret_cast<MishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(mish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./mish_data/bfloat16_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./mish_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(mish_test, test_mish_float32_large_3)
{
    system("rm -rf ./mish_data/");
    system("cp -r ../../../../activation/mish/tests/ut/op_kernel/mish_data ./");
    system("chmod -R 755 ./mish_data/");
    system("cd ./mish_data/ && python3 gen_data.py '(128, 256)' '(128, 256)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 128 * 256;
    uint32_t tileLength = 4096;

    GM_ADDR x = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR y = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(MishTilingDataTest)));

    std::string fileName = "./mish_data/float32_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(x, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    MishTilingDataTest* tilingDatafromBin = reinterpret_cast<MishTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = tileLength;

    ICPU_RUN_KF(mish, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./mish_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(y, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./mish_data/ && python3 compare_data.py 'float32'");
}