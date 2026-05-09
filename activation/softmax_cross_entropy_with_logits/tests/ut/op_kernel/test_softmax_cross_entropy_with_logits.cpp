/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_softmax_cross_entropy_with_logits.cpp
 * \brief softmax_cross_entropy_with_logits kernel unit test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "tiling_case_executor.h"
#include "../op_host/arch35/softmax_cross_entropy_with_logits_tiling.cpp"

using namespace std;

extern "C" __global__ __aicore__ void softmax_cross_entropy_with_logits(GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop, GM_ADDR workspace, GM_ADDR tiling);

class SoftmaxCrossEntropyWithLogitsKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "softmax_cross_entropy_with_logits kernel test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./softmax_cross_entropy_with_logits_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "softmax_cross_entropy_with_logits kernel test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SoftmaxCrossEntropyWithLogitsKernelTest::rootPath = "../../../../";
const std::string SoftmaxCrossEntropyWithLogitsKernelTest::dataPath = rootPath + "activation/softmax_cross_entropy_with_logits/tests/ut/op_kernel/softmax_cross_entropy_with_logits_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

// Test case 1: Float16, small shape, full load mode
TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_case_float16_full_load)
{
    optiling::SoftmaxCrossEntropyWithLogitsRegbaseTiling compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftmaxCrossEntropyWithLogits",
        {
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // features
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // labels
        },
        {
            {{{128}, {128}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // loss
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // backprop
        },
        nullptr);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    
    uint32_t featuresCount = 128 * 64;
    uint32_t labelsCount = 128 * 64;
    uint32_t lossCount = 128;
    uint32_t backpropCount = 128 * 64;
    
    size_t featuresByteSize = featuresCount * sizeof(half);
    size_t labelsByteSize = labelsCount * sizeof(half);
    size_t lossByteSize = lossCount * sizeof(half);
    size_t backpropByteSize = backpropCount * sizeof(half);
    
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(CeilAlign(featuresByteSize, 32));
    uint8_t* labels = (uint8_t*)AscendC::GmAlloc(CeilAlign(labelsByteSize, 32));
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(CeilAlign(lossByteSize, 32));
    uint8_t* backprop = (uint8_t*)AscendC::GmAlloc(CeilAlign(backpropByteSize, 32));
    
    ReadFile("./softmax_cross_entropy_with_logits_data/float16_features.bin", featuresByteSize, features, featuresByteSize);
    ReadFile("./softmax_cross_entropy_with_logits_data/float16_labels.bin", labelsByteSize, labels, labelsByteSize);
    
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_cross_entropy_with_logits, tilingInfo.blockNum, features, labels, loss, backprop, workspace, tiling);
    
    WriteFile("./softmax_cross_entropy_with_logits_data/float16_loss_output.bin", loss, lossByteSize);
    WriteFile("./softmax_cross_entropy_with_logits_data/float16_backprop_output.bin", backprop, backpropByteSize);
    
    AscendC::GmFree((void*)features);
    AscendC::GmFree((void*)labels);
    AscendC::GmFree((void*)loss);
    AscendC::GmFree((void*)backprop);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    
    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 compare_data.py 'float16'");
}

// Test case 2: Float32, medium shape, full load mode
TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_case_float32_full_load)
{
    optiling::SoftmaxCrossEntropyWithLogitsRegbaseTiling compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftmaxCrossEntropyWithLogits",
        {
            {{{256, 128}, {256, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // features
            {{{256, 128}, {256, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // labels
        },
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},  // loss
            {{{256, 128}, {256, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // backprop
        },
        nullptr);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 gen_data.py '(256, 128)' 'float32'");
    
    uint32_t featuresCount = 256 * 128;
    uint32_t labelsCount = 256 * 128;
    uint32_t lossCount = 256;
    uint32_t backpropCount = 256 * 128;
    
    size_t featuresByteSize = featuresCount * sizeof(float);
    size_t labelsByteSize = labelsCount * sizeof(float);
    size_t lossByteSize = lossCount * sizeof(float);
    size_t backpropByteSize = backpropCount * sizeof(float);
    
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(CeilAlign(featuresByteSize, 32));
    uint8_t* labels = (uint8_t*)AscendC::GmAlloc(CeilAlign(labelsByteSize, 32));
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(CeilAlign(lossByteSize, 32));
    uint8_t* backprop = (uint8_t*)AscendC::GmAlloc(CeilAlign(backpropByteSize, 32));
    
    ReadFile("./softmax_cross_entropy_with_logits_data/float32_features.bin", featuresByteSize, features, featuresByteSize);
    ReadFile("./softmax_cross_entropy_with_logits_data/float32_labels.bin", labelsByteSize, labels, labelsByteSize);
    
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_cross_entropy_with_logits, tilingInfo.blockNum, features, labels, loss, backprop, workspace, tiling);
    
    WriteFile("./softmax_cross_entropy_with_logits_data/float32_loss_output.bin", loss, lossByteSize);
    WriteFile("./softmax_cross_entropy_with_logits_data/float32_backprop_output.bin", backprop, backpropByteSize);
    
    AscendC::GmFree((void*)features);
    AscendC::GmFree((void*)labels);
    AscendC::GmFree((void*)loss);
    AscendC::GmFree((void*)backprop);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    
    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 compare_data.py 'float32'");
}

// Test case 3: Float16, large R axis, split R mode
TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_case_float16_split_r)
{
    optiling::SoftmaxCrossEntropyWithLogitsRegbaseTiling compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftmaxCrossEntropyWithLogits",
        {
            {{{64, 1024}, {64, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // features
            {{{64, 1024}, {64, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // labels
        },
        {
            {{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // loss
            {{{64, 1024}, {64, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // backprop
        },
        nullptr);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 gen_data.py '(64, 1024)' 'float16'");
    
    uint32_t featuresCount = 64 * 1024;
    uint32_t labelsCount = 64 * 1024;
    uint32_t lossCount = 64;
    uint32_t backpropCount = 64 * 1024;
    
    size_t featuresByteSize = featuresCount * sizeof(half);
    size_t labelsByteSize = labelsCount * sizeof(half);
    size_t lossByteSize = lossCount * sizeof(half);
    size_t backpropByteSize = backpropCount * sizeof(half);
    
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(CeilAlign(featuresByteSize, 32));
    uint8_t* labels = (uint8_t*)AscendC::GmAlloc(CeilAlign(labelsByteSize, 32));
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(CeilAlign(lossByteSize, 32));
    uint8_t* backprop = (uint8_t*)AscendC::GmAlloc(CeilAlign(backpropByteSize, 32));
    
    ReadFile("./softmax_cross_entropy_with_logits_data/float16_features_large.bin", featuresByteSize, features, featuresByteSize);
    ReadFile("./softmax_cross_entropy_with_logits_data/float16_labels_large.bin", labelsByteSize, labels, labelsByteSize);
    
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_cross_entropy_with_logits, tilingInfo.blockNum, features, labels, loss, backprop, workspace, tiling);
    
    WriteFile("./softmax_cross_entropy_with_logits_data/float16_loss_large_output.bin", loss, lossByteSize);
    WriteFile("./softmax_cross_entropy_with_logits_data/float16_backprop_large_output.bin", backprop, backpropByteSize);
    
    AscendC::GmFree((void*)features);
    AscendC::GmFree((void*)labels);
    AscendC::GmFree((void*)loss);
    AscendC::GmFree((void*)backprop);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    
    system("cd ./softmax_cross_entropy_with_logits_data/ && python3 compare_data.py 'float16' '_large'");
}