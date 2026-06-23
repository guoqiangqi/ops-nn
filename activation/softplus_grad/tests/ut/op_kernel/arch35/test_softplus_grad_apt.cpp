/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

#define __SOFTPLUS_GRAD_TILING_KEY_H__
#include "../../../../op_kernel/arch35/softplus_grad_tiling_data.h"
#include "../../../../op_kernel/softplus_grad_apt.cpp"

using namespace std;

// Helper: compute tiling data for single-core execution
static void SetupTilingData(SoftplusGradTilingData* tiling, uint64_t dataNum, uint32_t typeLength) {
    const uint32_t BLOCK_SIZE = 512;
    const uint32_t COMPUTE_ALIGNMENT = 256;
    uint32_t computeAlign = COMPUTE_ALIGNMENT / typeLength;

    // Use tileDataNum that can hold all data in one tile for small shapes
    uint32_t tileDataNum = computeAlign;
    while (tileDataNum < dataNum) {
        tileDataNum += computeAlign;
    }
    // Ensure tileDataNum is aligned to computeAlign
    tileDataNum = ((tileDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    if (tileDataNum == 0) {
        tileDataNum = computeAlign;
    }

    uint64_t coreNum = 1;
    uint64_t dataPerCore = dataNum;

    uint64_t remainderCores = dataNum % coreNum;

    uint64_t smallActualCoreDataNum = dataPerCore;
    uint64_t bigActualCoreDataNum = (remainderCores > 0) ? (dataPerCore + 1) : dataPerCore;

    uint32_t smallTileNum = smallActualCoreDataNum / tileDataNum;
    uint32_t smallTailDataNum = smallActualCoreDataNum % tileDataNum;
    if (smallTailDataNum == 0 && smallTileNum > 0) {
        smallTailDataNum = tileDataNum;
        smallTileNum -= 1;
    }
    uint32_t finalSmallTileNum = smallTileNum + 1;

    uint32_t bigTileNum = bigActualCoreDataNum / tileDataNum;
    uint32_t bigTailDataNum = bigActualCoreDataNum % tileDataNum;
    if (bigTailDataNum == 0 && bigTileNum > 0) {
        bigTailDataNum = tileDataNum;
        bigTileNum -= 1;
    }
    uint32_t finalBigTileNum = bigTileNum + 1;

    uint32_t smallCoreDataNum = finalSmallTileNum * tileDataNum;
    uint32_t bigCoreDataNum = finalBigTileNum * tileDataNum;

    uint32_t alignedSmallTail = ((smallTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    uint32_t alignedBigTail = ((bigTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;

    tiling->typeLength = typeLength;
    tiling->tileDataNum = tileDataNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->actualSmallCoreDataNum = smallActualCoreDataNum;
    tiling->actualBigCoreDataNum = bigActualCoreDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = remainderCores;
    tiling->smallprocessDataNum_computes = tileDataNum;
    tiling->bigprocessDataNum_computes = tileDataNum;
    tiling->tailsmallprocessDataNum_computes = alignedSmallTail;
    tiling->tailbigprocessDataNum_computes = alignedBigTail;
    tiling->isSmallShape = (smallActualCoreDataNum < computeAlign || bigActualCoreDataNum < computeAlign) ? 1 : 0;
}

template <typename T>
static void softplus_grad_kernel_fn(GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                     GM_ADDR workspace, GM_ADDR tiling) {
    const SoftplusGradTilingData* tilingData = reinterpret_cast<const SoftplusGradTilingData*>(tiling);
    AscendC::TPipe pipe;
    KernelSoftplusGrad<T> op;
    op.Init(&pipe, gradOutput, inputFeatures, gradInput, workspace, *tilingData);
    op.Process();
}

class softplus_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "softplus_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "softplus_grad_test TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./softplus_grad_data");
    }
};

// ============================================================================
// FP32 Tests
// ============================================================================

// Test: FP32, small shape (10 elements, triggers DataCopyPad path)
TEST_F(softplus_grad_test, test_fp32_small_shape)
{
    size_t dataNum = 10;
    size_t xByteSize = dataNum * sizeof(float);
    size_t yByteSize = dataNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(10)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP32, regular shape (256 elements, aligned)
TEST_F(softplus_grad_test, test_fp32_regular)
{
    size_t dataNum = 256;
    size_t xByteSize = dataNum * sizeof(float);
    size_t yByteSize = dataNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(256)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP32, multi-dimensional shape (2, 4, 32 = 256 elements)
TEST_F(softplus_grad_test, test_fp32_multidim)
{
    size_t dataNum = 2 * 4 * 32;
    size_t xByteSize = dataNum * sizeof(float);
    size_t yByteSize = dataNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(2, 4, 32)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP32, large shape (4096 elements, multi-tile)
TEST_F(softplus_grad_test, test_fp32_large)
{
    size_t dataNum = 4096;
    size_t xByteSize = dataNum * sizeof(float);
    size_t yByteSize = dataNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(4096)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ============================================================================
// FP16 Tests
// ============================================================================

// Test: FP16, regular shape (512 elements, aligned)
TEST_F(softplus_grad_test, test_fp16_regular)
{
    size_t dataNum = 512;
    size_t xByteSize = dataNum * sizeof(uint16_t);
    size_t yByteSize = dataNum * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(512)'", "float16"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(uint16_t));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<half>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP16, small shape (16 elements, triggers DataCopyPad path)
TEST_F(softplus_grad_test, test_fp16_small_shape)
{
    size_t dataNum = 16;
    size_t xByteSize = dataNum * sizeof(uint16_t);
    size_t yByteSize = dataNum * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(16)'", "float16"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(uint16_t));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<half>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP16, large shape (4096 elements, multi-tile)
TEST_F(softplus_grad_test, test_fp16_large)
{
    size_t dataNum = 4096;
    size_t xByteSize = dataNum * sizeof(uint16_t);
    size_t yByteSize = dataNum * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(4096)'", "float16"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(uint16_t));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<half>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ============================================================================
// BF16 Tests
// ============================================================================

// Test: BF16, regular shape (256 elements)
TEST_F(softplus_grad_test, test_bf16_regular)
{
    size_t dataNum = 256;
    size_t xByteSize = dataNum * sizeof(uint16_t);  // bfloat16 is 2 bytes
    size_t yByteSize = dataNum * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(256)'", "bfloat16"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(uint16_t));  // bfloat16 is 2 bytes

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<bfloat16_t>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: BF16, small shape (16 elements)
TEST_F(softplus_grad_test, test_bf16_small_shape)
{
    size_t dataNum = 16;
    size_t xByteSize = dataNum * sizeof(uint16_t);
    size_t yByteSize = dataNum * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(16)'", "bfloat16"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(uint16_t));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<bfloat16_t>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ============================================================================
// Edge Case Tests
// ============================================================================

// Test: FP32, scalar (1 element)
TEST_F(softplus_grad_test, test_fp32_scalar)
{
    size_t dataNum = 1;
    // Allocate at least computeAlign elements to avoid buffer issues
    size_t allocNum = 64;  // computeAlign for float32
    size_t xByteSize = allocNum * sizeof(float);
    size_t yByteSize = allocNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(1)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    size_t actualInputSize = dataNum * sizeof(float);
    ReadFile(path + "/softplus_grad_data/input_gradients.bin", actualInputSize, gradients, actualInputSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", actualInputSize, features, actualInputSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, actualInputSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test: FP32, non-aligned shape (100 elements, not aligned to 64)
TEST_F(softplus_grad_test, test_fp32_non_aligned)
{
    size_t dataNum = 100;
    size_t xByteSize = dataNum * sizeof(float);
    size_t yByteSize = dataNum * sizeof(float);
    size_t tiling_data_size = sizeof(SoftplusGradTilingData);

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* features = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* backprops = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment("activation/softplus_grad/tests/ut/op_kernel/softplus_grad_data", "softplus_grad_data");
    kernel_ut::RunGenData("./softplus_grad_data", {"'(100)'", "float32"});

    std::string path = kernel_ut::GetTestWorkDir();

    SoftplusGradTilingData* tilingData = reinterpret_cast<SoftplusGradTilingData*>(tiling);
    SetupTilingData(tilingData, dataNum, sizeof(float));

    ReadFile(path + "/softplus_grad_data/input_gradients.bin", xByteSize, gradients, xByteSize);
    ReadFile(path + "/softplus_grad_data/input_features.bin", xByteSize, features, xByteSize);

    auto KernelFn = [](GM_ADDR g, GM_ADDR f, GM_ADDR b, GM_ADDR w, GM_ADDR t) {
        softplus_grad_kernel_fn<float>(g, f, b, w, t);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFn, blockDim, gradients, features, backprops, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/softplus_grad_data/output.bin", backprops, yByteSize);

    AscendC::GmFree(gradients);
    AscendC::GmFree(features);
    AscendC::GmFree(backprops);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
