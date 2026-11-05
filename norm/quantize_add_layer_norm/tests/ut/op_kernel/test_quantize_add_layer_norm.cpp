/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "quantize_add_layer_norm_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" void quantize_add_layer_norm(uint8_t* x1, uint8_t* x2, uint8_t* gamma, uint8_t* beta, uint8_t* bias,
                                        uint8_t* scales, uint8_t* zeroPoints, uint8_t* y, uint8_t* x,
                                        uint8_t* workspace, uint8_t* tiling);

namespace {
std::vector<int8_t> RunFp16PerChannelFloatParams(const std::vector<uint16_t>& x1Data,
                                                 const std::vector<uint16_t>& gammaData,
                                                 const std::vector<float>& scalesData,
                                                 const std::vector<float>& zeroPointsData)
{
    const uint32_t numLastDim = static_cast<uint32_t>(x1Data.size());
    const size_t inputByteSize = numLastDim * sizeof(uint16_t);
    const size_t paramByteSize = numLastDim * sizeof(float);
    const uint32_t blockDim = 1;

    uint8_t* x1 = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* x2 = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* gamma = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* beta = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* bias = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* scales = static_cast<uint8_t*>(AscendC::GmAlloc(paramByteSize));
    uint8_t* zeroPoints = zeroPointsData.empty() ? nullptr : static_cast<uint8_t*>(AscendC::GmAlloc(paramByteSize));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(numLastDim * sizeof(int8_t)));
    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(numLastDim * blockDim * sizeof(float) * 4));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(QuantizeAddLayerNormTilingData)));

    std::memcpy(x1, x1Data.data(), inputByteSize);
    std::memset(x2, 0, inputByteSize);
    std::memcpy(gamma, gammaData.data(), inputByteSize);
    std::memset(beta, 0, inputByteSize);
    std::memset(bias, 0, inputByteSize);
    std::memcpy(scales, scalesData.data(), paramByteSize);
    if (zeroPoints != nullptr) {
        std::memcpy(zeroPoints, zeroPointsData.data(), paramByteSize);
    }

    auto* tilingData = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);
    tilingData->numCore = blockDim;
    tilingData->numLastDim = numLastDim;
    tilingData->numFirstDim = 1;
    tilingData->firstDimPerCore = 1;
    tilingData->firstDimPerCoreTail = 1;
    tilingData->firstDimPerTime = 1;
    tilingData->aveFactor = 1.0f / numLastDim;
    tilingData->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                tiling);

    std::vector<int8_t> output(numLastDim);
    std::memcpy(output.data(), y, numLastDim * sizeof(int8_t));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    if (zeroPoints != nullptr) {
        AscendC::GmFree(zeroPoints);
    }
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    return output;
}
} // namespace

class quantize_add_layer_norm_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "quantize_add_layer_norm_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "quantize_add_layer_norm_test TearDown\n" << endl; }
};

TEST_F(quantize_add_layer_norm_test, fp16_per_channel_float32_quant_params)
{
    constexpr uint32_t kWidth = 32;
    std::vector<uint16_t> x1(kWidth, 0x3c00);               // +1 in fp16
    std::fill(x1.begin(), x1.begin() + kWidth / 2, 0xbc00); // -1 in fp16
    std::vector<uint16_t> gamma(kWidth, 0x3a00);            // 0.75 in fp16
    std::vector<float> scales(kWidth);
    for (uint32_t i = 0; i < kWidth; ++i) {
        scales[i] = (i % 2 == 0) ? 2.5f : 0.375f;
    }
    auto scaleOutput = RunFp16PerChannelFloatParams(x1, gamma, scales, {});
    for (uint32_t i = 0; i < kWidth; ++i) {
        const bool negative = i < kWidth / 2;
        const int8_t expected = (i % 2 == 0) ? 0 : (negative ? -2 : 2);
        EXPECT_EQ(scaleOutput[i], expected) << "scale channel " << i;
    }

    // With zero normalized values, the expected quantized result is round(0 + 1.25) == 1.
    // This independently checks that optional FLOAT32 zero_points are read as FLOAT32.
    std::vector<uint16_t> zeroInput(kWidth, 0);
    std::vector<uint16_t> zeroGamma(kWidth, 0);
    // Vary offsets by channel so a wrong element type or channel index is observable.
    std::vector<float> zeroPoints(kWidth);
    for (uint32_t i = 0; i < kWidth; ++i) {
        zeroPoints[i] = (i % 2 == 0) ? 1.499f : 0.25f;
    }
    auto offsetOutput = RunFp16PerChannelFloatParams(zeroInput, zeroGamma, scales, zeroPoints);
    for (uint32_t i = 0; i < kWidth; ++i) {
        const int8_t expected = (i % 2 == 0) ? 1 : 0;
        EXPECT_EQ(offsetOutput[i], expected) << "zero point channel " << i;
    }
}

TEST_F(quantize_add_layer_norm_test, test_case_bf16_per_channel)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(short);
    size_t gammaBetaByteSize = D * sizeof(short);
    size_t xOutByteSize = N * D * sizeof(short);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 2;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 5;
    tilingDatafromBin->firstDimPerCoreTail = 3;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(3100);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    ICPU_SET_TILING_KEY(3000);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

// TEST_F(quantize_add_layer_norm_test, test_case_fp32_per_channel)
// {
//     int N = 8;
//     int D = 1024;
//     size_t inputByteSize = N * D * sizeof(float);
//     size_t gammaBetaByteSize = D * sizeof(float);
//     size_t xOutByteSize = N * D * sizeof(float);
//     size_t yOutByteSize = N * D * sizeof(char);
//     size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

//     uint32_t blockDim = 2;
//     uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
//     uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
//     uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* scales = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
//     uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

//     char* path_ = get_current_dir_name();
//     string path(path_);

//     QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

//     tilingDatafromBin->numCore = blockDim;
//     tilingDatafromBin->numLastDim = D;
//     tilingDatafromBin->numFirstDim = N;
//     tilingDatafromBin->firstDimPerCore = 5;
//     tilingDatafromBin->firstDimPerCoreTail = 3;
//     tilingDatafromBin->firstDimPerTime = 1;
//     tilingDatafromBin->aveFactor = 1.0 / D;
//     tilingDatafromBin->eps = 0.00001;
//     AscendC::SetKernelMode(KernelMode::AIV_MODE);

//     // single row bf16 per channel
//     ICPU_SET_TILING_KEY(2100);
//     ICPU_RUN_KF(
//         quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
//         (uint8_t*)(tilingDatafromBin));

//     ICPU_SET_TILING_KEY(2000);
//     ICPU_RUN_KF(
//         quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
//         (uint8_t*)(tilingDatafromBin));

//     AscendC::GmFree(x1);
//     AscendC::GmFree(x2);
//     AscendC::GmFree(gamma);
//     AscendC::GmFree(beta);
//     AscendC::GmFree(bias);
//     AscendC::GmFree(scales);
//     AscendC::GmFree(zeroPoints);
//     AscendC::GmFree(y);
//     AscendC::GmFree(x);
//     AscendC::GmFree(workspace);
//     AscendC::GmFree(tiling);
//     free(path_);
// }

TEST_F(quantize_add_layer_norm_test, test_case_fp16_per_channel)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(short);
    size_t gammaBetaByteSize = D * sizeof(short);
    size_t quantParamByteSize = D * sizeof(float);
    size_t xOutByteSize = N * D * sizeof(short);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 2;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    std::fill_n(reinterpret_cast<float*>(scales), D, 1.0f);
    std::fill_n(reinterpret_cast<float*>(zeroPoints), D, 0.0f);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 5;
    tilingDatafromBin->firstDimPerCoreTail = 3;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(1100);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));
    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_add_layer_norm_test, test_case_fp16_per_tensor)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(short);
    size_t gammaBetaByteSize = D * sizeof(short);
    size_t quantParamByteSize = 16 * sizeof(float);
    size_t xOutByteSize = N * D * sizeof(short);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 2;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    std::fill_n(reinterpret_cast<float*>(scales), 16, 1.0f);
    std::fill_n(reinterpret_cast<float*>(zeroPoints), 16, 0.0f);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 5;
    tilingDatafromBin->firstDimPerCoreTail = 3;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(1101);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_add_layer_norm_test, test_case_bf16_per_tensor)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(short);
    size_t gammaBetaByteSize = D * sizeof(short);
    size_t xOutByteSize = N * D * sizeof(short);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 2;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 5;
    tilingDatafromBin->firstDimPerCoreTail = 3;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(3101);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_add_layer_norm_test, test_case_fp32_per_tensor)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(float);
    size_t gammaBetaByteSize = D * sizeof(float);
    size_t xOutByteSize = N * D * sizeof(float);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 2;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 5;
    tilingDatafromBin->firstDimPerCoreTail = 3;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(2101);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_add_layer_norm_test, test_case_bf16_fp16_per_channel_v2)
{
    int N = 8;
    int D = 1024;
    size_t inputByteSize = N * D * sizeof(short);
    size_t gammaBetaByteSize = D * sizeof(short);
    size_t quantParamByteSize = D * sizeof(float);
    size_t xOutByteSize = N * D * sizeof(short);
    size_t yOutByteSize = N * D * sizeof(char);
    size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

    uint32_t blockDim = 8;
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scalesBf16 = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* zeroPointsBf16 = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
    uint8_t* scalesFp16 = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* zeroPointsFp16 = (uint8_t*)AscendC::GmAlloc(quantParamByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    std::fill_n(reinterpret_cast<uint16_t*>(scalesBf16), D, 0x3f80);
    std::fill_n(reinterpret_cast<uint16_t*>(zeroPointsBf16), D, 0);
    std::fill_n(reinterpret_cast<float*>(scalesFp16), D, 1.0f);
    std::fill_n(reinterpret_cast<float*>(zeroPointsFp16), D, 0.0f);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

    tilingDatafromBin->numCore = blockDim;
    tilingDatafromBin->numLastDim = D;
    tilingDatafromBin->numFirstDim = N;
    tilingDatafromBin->firstDimPerCore = 1;
    tilingDatafromBin->firstDimPerCoreTail = 1;
    tilingDatafromBin->firstDimPerTime = 1;
    tilingDatafromBin->aveFactor = 1.0 / D;
    tilingDatafromBin->eps = 0.00001;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // single row bf16 per channel
    ICPU_SET_TILING_KEY(3002);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scalesBf16, zeroPointsBf16, y, x,
                workspace, (uint8_t*)(tilingDatafromBin));
    ICPU_SET_TILING_KEY(3102);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scalesBf16, zeroPointsBf16, y, x,
                workspace, (uint8_t*)(tilingDatafromBin));
    ICPU_SET_TILING_KEY(1002);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scalesFp16, zeroPointsFp16, y, x,
                workspace, (uint8_t*)(tilingDatafromBin));
    ICPU_SET_TILING_KEY(1102);
    ICPU_RUN_KF(quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scalesFp16, zeroPointsFp16, y, x,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(scalesBf16);
    AscendC::GmFree(zeroPointsBf16);
    AscendC::GmFree(scalesFp16);
    AscendC::GmFree(zeroPointsFp16);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

// TEST_F(quantize_add_layer_norm_test, test_case_fp32_per_channel_v2)
// {
//     int N = 8;
//     int D = 1024;
//     size_t inputByteSize = N * D * sizeof(float);
//     size_t gammaBetaByteSize = D * sizeof(float);
//     size_t xOutByteSize = N * D * sizeof(float);
//     size_t yOutByteSize = N * D * sizeof(char);
//     size_t tiling_data_size = sizeof(QuantizeAddLayerNormTilingData);

//     uint32_t blockDim = 8;
//     uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
//     uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
//     uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* bias = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* scales = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(gammaBetaByteSize);
//     uint8_t* y = (uint8_t*)AscendC::GmAlloc(yOutByteSize);
//     uint8_t* x = (uint8_t*)AscendC::GmAlloc(xOutByteSize);
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(D * blockDim * sizeof(float) * 4);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

//     char* path_ = get_current_dir_name();
//     string path(path_);

//     QuantizeAddLayerNormTilingData* tilingDatafromBin = reinterpret_cast<QuantizeAddLayerNormTilingData*>(tiling);

//     tilingDatafromBin->numCore = blockDim;
//     tilingDatafromBin->numLastDim = D;
//     tilingDatafromBin->numFirstDim = N;
//     tilingDatafromBin->firstDimPerCore = 1;
//     tilingDatafromBin->firstDimPerCoreTail = 1;
//     tilingDatafromBin->firstDimPerTime = 1;
//     tilingDatafromBin->aveFactor = 1.0 / D;
//     tilingDatafromBin->eps = 0.00001;
//     AscendC::SetKernelMode(KernelMode::AIV_MODE);

//     // single row bf16 per channel
//     ICPU_SET_TILING_KEY(2002);
//     ICPU_RUN_KF(
//         quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
//         (uint8_t*)(tilingDatafromBin));
//     ICPU_SET_TILING_KEY(2102);
//     ICPU_RUN_KF(
//         quantize_add_layer_norm, blockDim, x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, workspace,
//         (uint8_t*)(tilingDatafromBin));

//     AscendC::GmFree(x1);
//     AscendC::GmFree(x2);
//     AscendC::GmFree(gamma);
//     AscendC::GmFree(beta);
//     AscendC::GmFree(bias);
//     AscendC::GmFree(scales);
//     AscendC::GmFree(zeroPoints);
//     AscendC::GmFree(y);
//     AscendC::GmFree(x);
//     AscendC::GmFree(workspace);
//     AscendC::GmFree(tiling);
//     free(path_);
// }
