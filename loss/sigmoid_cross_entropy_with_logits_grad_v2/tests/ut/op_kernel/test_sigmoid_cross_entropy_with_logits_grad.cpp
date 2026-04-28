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

extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_grad_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout, GM_ADDR weight, GM_ADDR posWeight, GM_ADDR gradient,
    GM_ADDR workspace, GM_ADDR tiling);

using namespace std;
using namespace Ops::Base;

struct SigmoidCrossEntropyWithLogitsGradV2TilingDataTest {
    uint64_t totalLength;
    uint64_t schMode;
};

class sigmoid_cross_entropy_with_logits_grad_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sigmoid_cross_entropy_with_logits_grad_v2 SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sigmoid_cross_entropy_with_logits_grad_v2 TearDown" << endl;
    }
};

TEST_F(logsigmoid_grad_test, test_logsigmoid_grad_float32_0)
{
    system("rm -rf ./sigmoid_cross_entropy_with_logits_grad_v2_data/");
    system("cp -r ../../../../loss/sigmoid_cross_entropy_with_logits_grad_v2/tests/ut/op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_data ./");
    system("chmod -R 755 ./sigmoid_cross_entropy_with_logits_grad_v2_data/");
    system("cd ./sigmoid_cross_entropy_with_logits_grad_v2_data/ && python3 gen_data.py '(8)' '(8)' '(1)' '(8)' '(8)' '(8)' 'float32'");

    uint32_t blockDim = 8;
    uint64_t totalLength = 8;
    uint64_t gradOutputTotalLength = 1;

    GM_ADDR predict = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR target = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR gradOutput = reinterpret_cast<GM_ADDR>(malloc(gradOutputTotalLength * sizeof(float)));
    GM_ADDR weightOptional = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR posWeightOptional = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR gradient = reinterpret_cast<GM_ADDR>(malloc(totalLength * sizeof(float)));
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(malloc(1024));
    GM_ADDR tiling = reinterpret_cast<GM_ADDR>(malloc(sizeof(SigmoidCrossEntropyWithLogitsGradV2TilingDataTest)));

    std::string fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_predict_input.bin";
    FILE* fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(predict, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_target_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(target, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_gradOutput_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradOutput, 1, gradOutputTotalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_weightOptional_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(weightOptional, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_posWeightOptional_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(weightOptional, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_gradient_input.bin";
    fp = fopen(fileName.c_str(), "rb");
    if (fp == nullptr) {
        cout << "Failed to open input file: " << fileName << endl;
        return;
    }
    fread(gradient, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    SigmoidCrossEntropyWithLogitsGradV2TilingDataTest* tilingDatafromBin =
            reinterpret_cast<SigmoidCrossEntropyWithLogitsGradV2TilingDataTest*>(tiling);
    tilingDatafromBin->totalLength = totalLength;
    tilingDatafromBin->schMode = 0;

    ICPU_RUN_KF(sigmoid_cross_entropy_with_logits_grad_v2, blockDim, predict, target, gradOutput,
                    weightOptional, posWeightOptional, gradient, workspace, (uint8_t*)tilingDatafromBin);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_output.bin";
    fp = fopen(fileName.c_str(), "wb");
    fwrite(gradient, 1, totalLength * sizeof(float), fp);
    fclose(fp);

    system("cd ./logsigmoid_grad_data/ && python3 compare_data.py 'float32'");
}