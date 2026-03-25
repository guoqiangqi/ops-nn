/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /*!
* \file test_adaptive_avg_pool2d.cpp
* \brief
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

extern "C" __global__ __aicore__ void adaptive_avg_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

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

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_simt_bfloat16_large_batch)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 8 * 64 * 128 * 128 * sizeof(bfloat16_t);
    size_t outputByteSize = 8 * 64 * 64 * 64 * sizeof(bfloat16_t);
    size_t tilingDataSize = sizeof(AdaptivePool2DSimtTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptivePool2DSimtTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptivePool2DSimtTilingData*>(tiling);
    tilingDatafromBin->nDim = 8;
    tilingDatafromBin->cDim = 64;
    tilingDatafromBin->hInDim = 128;
    tilingDatafromBin->wInDim = 128;
    tilingDatafromBin->hOutDim = 64;
    tilingDatafromBin->wOutDim = 64;

    ICPU_SET_TILING_KEY(2UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_simt_float32_small_size)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 16 * 8 * 8 * sizeof(float);
    size_t outputByteSize = 1 * 16 * 4 * 4 * sizeof(float);
    size_t tilingDataSize = sizeof(AdaptivePool2DSimtTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptivePool2DSimtTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptivePool2DSimtTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 16;
    tilingDatafromBin->hInDim = 8;
    tilingDatafromBin->wInDim = 8;
    tilingDatafromBin->hOutDim = 4;
    tilingDatafromBin->wOutDim = 4;

    ICPU_SET_TILING_KEY(2UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_case_simt_float16_single_channel)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;
    size_t inputByteSize = 1 * 1 * 16 * 16 * sizeof(half);
    size_t outputByteSize = 1 * 1 * 8 * 8 * sizeof(half);
    size_t tilingDataSize = sizeof(AdaptivePool2DSimtTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdaptivePool2DSimtTilingData* tilingDatafromBin =
        reinterpret_cast<AdaptivePool2DSimtTilingData*>(tiling);
    tilingDatafromBin->nDim = 1;
    tilingDatafromBin->cDim = 1;
    tilingDatafromBin->hInDim = 16;
    tilingDatafromBin->wInDim = 16;
    tilingDatafromBin->hOutDim = 8;
    tilingDatafromBin->wOutDim = 8;

    ICPU_SET_TILING_KEY(2UL);

    ICPU_RUN_KF(adaptive_avg_pool2d, blockDim, input, output, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}