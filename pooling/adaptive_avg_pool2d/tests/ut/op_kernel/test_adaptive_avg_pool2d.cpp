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
#include <limits>
#include <float.h>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "adaptive_avg_pool2d_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" void adaptive_avg_pool2d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class AdaptiveAvgPool2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AdaptiveAvgPool2dKernelTest SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "AdaptiveAvgPool2dKernelTest TearDown\n" << endl;
    }
};

template <typename T>
void TestAdaptiveAvgPool2dKernel(
    uint64_t nDim, uint64_t cDim, uint64_t hInDim, uint64_t wInDim, 
    uint64_t hOutDim, uint64_t wOutDim, uint64_t tilingKey)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = nDim * cDim * hInDim * wInDim * sizeof(T);
    size_t outputByteSize = nDim * cDim * hOutDim * wOutDim * sizeof(T);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = nDim;
    tilingDatafromBin->cDim = cDim;
    tilingDatafromBin->hInDim = hInDim;
    tilingDatafromBin->wInDim = wInDim;
    tilingDatafromBin->hOutDim = hOutDim;
    tilingDatafromBin->wOutDim = wOutDim;

    ICPU_SET_TILING_KEY(tilingKey);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_normal)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 256, 64, 64, 32, 32, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_normal)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 256, 64, 64, 32, 32, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_bfloat16_normal)
{
    TestAdaptiveAvgPool2dKernel<bfloat16_t>(1, 256, 64, 64, 32, 32, 2UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_large)
{
    TestAdaptiveAvgPool2dKernel<float>(4, 128, 128, 128, 64, 64, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_large)
{
    TestAdaptiveAvgPool2dKernel<half>(2, 256, 96, 96, 48, 48, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_small)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 16, 8, 8, 4, 4, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_small)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 32, 16, 16, 8, 8, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_odd_size)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 64, 63, 65, 31, 33, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_odd_size)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 128, 97, 99, 49, 51, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_batch)
{
    TestAdaptiveAvgPool2dKernel<float>(8, 64, 32, 32, 16, 16, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_single_channel)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 1, 8, 8, 4, 4, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_single_channel)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 1, 16, 16, 8, 8, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_bfloat16_single_channel)
{
    TestAdaptiveAvgPool2dKernel<bfloat16_t>(1, 1, 32, 32, 16, 16, 2UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_large_batch)
{
    TestAdaptiveAvgPool2dKernel<float>(16, 32, 64, 64, 32, 32, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_large_batch)
{
    TestAdaptiveAvgPool2dKernel<half>(32, 16, 48, 48, 24, 24, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_min_size)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 1, 2, 2, 1, 1, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_min_size)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 1, 3, 3, 2, 2, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_bfloat16_min_size)
{
    TestAdaptiveAvgPool2dKernel<bfloat16_t>(1, 1, 4, 4, 2, 2, 2UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_uneven_ratio)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 64, 128, 64, 16, 8, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_uneven_ratio)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 128, 96, 48, 12, 6, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_square)
{
    TestAdaptiveAvgPool2dKernel<float>(1, 256, 128, 128, 64, 64, 0UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_square)
{
    TestAdaptiveAvgPool2dKernel<half>(1, 512, 64, 64, 32, 32, 1UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_bfloat16_square)
{
    TestAdaptiveAvgPool2dKernel<bfloat16_t>(1, 128, 32, 32, 16, 16, 2UL);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_normal)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 256 * 64 * 64 * sizeof(half);
    size_t outputByteSize = 1 * 256 * 32 * 32 * sizeof(half);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 256;
    tilingDatafromBin->hInDim = 64;
    tilingDatafromBin->wInDim = 64;
    tilingDatafromBin->hOutDim = 32;
    tilingDatafromBin->wOutDim = 32;

    ICPU_SET_TILING_KEY(1UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_bfloat16_normal)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 256 * 64 * 64 * sizeof(bfloat16_t);
    size_t outputByteSize = 1 * 256 * 32 * 32 * sizeof(bfloat16_t);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 256;
    tilingDatafromBin->hInDim = 64;
    tilingDatafromBin->wInDim = 64;
    tilingDatafromBin->hOutDim = 32;
    tilingDatafromBin->wOutDim = 32;

    ICPU_SET_TILING_KEY(2UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_large)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 4 * 128 * 128 * 128 * sizeof(float);
    size_t outputByteSize = 4 * 128 * 64 * 64 * sizeof(float);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 4;
    tilingDatafromBin->cDim = 128;
    tilingDatafromBin->hInDim = 128;
    tilingDatafromBin->wInDim = 128;
    tilingDatafromBin->hOutDim = 64;
    tilingDatafromBin->wOutDim = 64;

    ICPU_SET_TILING_KEY(0UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_large)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 2 * 256 * 96 * 96 * sizeof(half);
    size_t outputByteSize = 2 * 256 * 48 * 48 * sizeof(half);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 2;
    tilingDatafromBin->cDim = 256;
    tilingDatafromBin->hInDim = 96;
    tilingDatafromBin->wInDim = 96;
    tilingDatafromBin->hOutDim = 48;
    tilingDatafromBin->wOutDim = 48;

    ICPU_SET_TILING_KEY(1UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_small)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 16 * 8 * 8 * sizeof(float);
    size_t outputByteSize = 1 * 16 * 4 * 4 * sizeof(float);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 16;
    tilingDatafromBin->hInDim = 8;
    tilingDatafromBin->wInDim = 8;
    tilingDatafromBin->hOutDim = 4;
    tilingDatafromBin->wOutDim = 4;

    ICPU_SET_TILING_KEY(0UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_small)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 32 * 16 * 16 * sizeof(half);
    size_t outputByteSize = 1 * 32 * 8 * 8 * sizeof(half);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 32;
    tilingDatafromBin->hInDim = 16;
    tilingDatafromBin->wInDim = 16;
    tilingDatafromBin->hOutDim = 8;
    tilingDatafromBin->wOutDim = 8;

    ICPU_SET_TILING_KEY(1UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_odd_size)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 64 * 63 * 65 * sizeof(float);
    size_t outputByteSize = 1 * 64 * 31 * 33 * sizeof(float);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 64;
    tilingDatafromBin->hInDim = 63;
    tilingDatafromBin->wInDim = 65;
    tilingDatafromBin->hOutDim = 31;
    tilingDatafromBin->wOutDim = 33;

    ICPU_SET_TILING_KEY(0UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float16_odd_size)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 128 * 97 * 99 * sizeof(half);
    size_t outputByteSize = 1 * 128 * 49 * 51 * sizeof(half);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 128;
    tilingDatafromBin->hInDim = 97;
    tilingDatafromBin->wInDim = 99;
    tilingDatafromBin->hOutDim = 49;
    tilingDatafromBin->wOutDim = 51;

    ICPU_SET_TILING_KEY(1UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_float32_batch)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 8 * 64 * 32 * 32 * sizeof(float);
    size_t outputByteSize = 8 * 64 * 16 * 16 * sizeof(float);
    size_t tilingDataSize = sizeof(AdaptiveAvgPool2dTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptiveAvgPool2dTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptiveAvgPool2dTilingData*>(tiling);
    tilingDatafromBin->nDim = 8;
    tilingDatafromBin->cDim = 64;
    tilingDatafromBin->hInDim = 32;
    tilingDatafromBin->wInDim = 32;
    tilingDatafromBin->hOutDim = 16;
    tilingDatafromBin->wOutDim = 16;

    ICPU_SET_TILING_KEY(0UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}