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

extern "C" __global__ __aicore__ void prelu_grad_update(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights, GM_ADDR dx, GM_ADDR update, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

struct PReluGradUpdateTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
};

class p_relu_grad_update_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "p_relu_grad_update SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "p_relu_grad_update TearDown" << endl;
    }
};

TEST_F(p_relu_grad_update_test, test_p_relu_grad_update_float32_0)
{
    system("rm -rf ./p_relu_grad_update_data/");
    system("cp -r ../../../../activation/p_relu_grad_update/tests/ut/op_kernel/p_relu_grad_update_data ./");
    system("chmod -R 755 ./p_relu_grad_update_data/");
    system("cd ./p_relu_grad_update_data/ && python3 gen_data.py '(2, 4, 8, 8)' '(2, 4, 8, 8)' '(4)' 'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 2 * 4 * 8 * 8;
    uint32_t weightLength = 4;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR weights = reinterpret_cast<GM_ADDR>(malloc(weightLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR update = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(PReluGradUpdateTilingDataTest)));

    std::string fileName = "./p_relu_grad_update_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_weights_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(weights, 1, weightLength * sizeof(float), fp);
    fclose(fp);

    PReluGradUpdateTilingDataTest* tilingDatafromBin = reinterpret_cast<PReluGradUpdateTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 256;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(
        prelu_grad_update, blockDim, grads, features, weights, dx, update, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./p_relu_grad_update_data/float32_dx_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_update_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(update, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./p_relu_grad_update_data/ && python3 compare_data.py 'float32'");
}

TEST_F(p_relu_grad_update_test, test_p_relu_grad_update_float16_1)
{
    system("rm -rf ./p_relu_grad_update_data/");
    system("cp -r ../../../../activation/p_relu_grad_update/tests/ut/op_kernel/p_relu_grad_update_data ./");
    system("chmod -R 755 ./p_relu_grad_update_data/");
    system("cd ./p_relu_grad_update_data/ && python3 gen_data.py '(2, 4, 8, 8)' '(2, 4, 8, 8)' '(4)' 'float16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 2 * 4 * 8 * 8;
    uint32_t weightLength = 4;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR weights = reinterpret_cast<GM_ADDR>(malloc(weightLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR update = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(PReluGradUpdateTilingDataTest)));

    std::string fileName = "./p_relu_grad_update_data/float16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float16_weights_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(weights, 1, weightLength * sizeof(float), fp);
    fclose(fp);

    PReluGradUpdateTilingDataTest* tilingDatafromBin = reinterpret_cast<PReluGradUpdateTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 256;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(
        prelu_grad_update, blockDim, grads, features, weights, dx, update, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./p_relu_grad_update_data/float16_dx_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float16_update_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(update, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./p_relu_grad_update_data/ && python3 compare_data.py 'float16'");
}

TEST_F(p_relu_grad_update_test, test_p_relu_grad_update_bf16_2)
{
    system("rm -rf ./p_relu_grad_update_data/");
    system("cp -r ../../../../activation/p_relu_grad_update/tests/ut/op_kernel/p_relu_grad_update_data ./");
    system("chmod -R 755 ./p_relu_grad_update_data/");
    system("cd ./p_relu_grad_update_data/ && python3 gen_data.py '(2, 4, 8, 8)' '(2, 4, 8, 8)' '(4)' 'bfloat16'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 2 * 4 * 8 * 8;
    uint32_t weightLength = 4;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR weights = reinterpret_cast<GM_ADDR>(malloc(weightLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR update = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(PReluGradUpdateTilingDataTest)));

    std::string fileName = "./p_relu_grad_update_data/bfloat16_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/bfloat16_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/bfloat16_weights_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(weights, 1, weightLength * sizeof(float), fp);
    fclose(fp);

    PReluGradUpdateTilingDataTest* tilingDatafromBin = reinterpret_cast<PReluGradUpdateTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 256;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(
        prelu_grad_update, blockDim, grads, features, weights, dx, update, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./p_relu_grad_update_data/bfloat16_dx_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/bfloat16_update_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(update, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./p_relu_grad_update_data/ && python3 compare_data.py 'bfloat16'");
}

TEST_F(p_relu_grad_update_test, test_p_relu_grad_update_float32_large_3)
{
    system("rm -rf ./p_relu_grad_update_data/");
    system("cp -r ../../../../activation/p_relu_grad_update/tests/ut/op_kernel/p_relu_grad_update_data ./");
    system("chmod -R 755 ./p_relu_grad_update_data/");
    system(
        "cd ./p_relu_grad_update_data/ && python3 gen_data.py '(16, 64, 112, 112)' '(16, 64, 112, 112)' '(64)' "
        "'float32'");

    uint32_t blockDim = 8;
    uint32_t totalLength = 16 * 64 * 112 * 112;
    uint32_t weightLength = 64;

    GM_ADDR grads = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR features = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR weights = reinterpret_cast<GM_ADDR>(malloc(weightLength * sizeof(float)));
    GM_ADDR dx = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR update = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(16 * 1024 * 1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(PReluGradUpdateTilingDataTest)));

    std::string fileName = "./p_relu_grad_update_data/float32_grads_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    fread(grads, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_features_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(features, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_weights_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    fread(weights, 1, weightLength * sizeof(float), fp);
    fclose(fp);

    PReluGradUpdateTilingDataTest* tilingDatafromBin = reinterpret_cast<PReluGradUpdateTilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->tileLength = 4096;

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(
        prelu_grad_update, blockDim, grads, features, weights, dx, update, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./p_relu_grad_update_data/float32_dx_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(dx, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./p_relu_grad_update_data/float32_update_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(update, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./p_relu_grad_update_data/ && python3 compare_data.py 'float32'");
}