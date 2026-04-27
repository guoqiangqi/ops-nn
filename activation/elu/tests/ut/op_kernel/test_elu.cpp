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
 * \file test_elu.cpp
 * \brief elu kernel unit test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/arch35/elu_tiling_struct.h"
#include <cstdint>

using namespace std;
using namespace EluNs;

extern "C" __global__ __aicore__ void elu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class elu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_test TearDown\n" << endl;
    }
};

TEST_F(elu_test, test_case_fp16_default_alpha)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(half);
    size_t tiling_data_size = sizeof(EluTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);

    tilingDatafromBin->baseTiling.blockNum = 2;
    tilingDatafromBin->baseTiling.totalDataNum = 128 * 256;
    tilingDatafromBin->baseTiling.tileDataNum = 16384;
    tilingDatafromBin->baseTiling.bigCoreDataNum = 16384;
    tilingDatafromBin->baseTiling.smallCoreDataNum = 16384;
    tilingDatafromBin->baseTiling.finalBigTileNum = 1;
    tilingDatafromBin->baseTiling.finalSmallTileNum = 1;
    tilingDatafromBin->baseTiling.bigTailDataNum = 16384;
    tilingDatafromBin->baseTiling.smallTailDataNum = 16384;
    tilingDatafromBin->baseTiling.tailBlockNum = 0;
    tilingDatafromBin->alpha = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);

    auto elu_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_test, test_case_fp32_default_alpha)
{
    size_t inputXSize = 64 * 128 * sizeof(float);
    size_t outputYSize = 64 * 128 * sizeof(float);
    size_t tiling_data_size = sizeof(EluTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);

    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.totalDataNum = 64 * 128;
    tilingDatafromBin->baseTiling.tileDataNum = 8192;
    tilingDatafromBin->baseTiling.bigCoreDataNum = 8192;
    tilingDatafromBin->baseTiling.smallCoreDataNum = 8192;
    tilingDatafromBin->baseTiling.finalBigTileNum = 1;
    tilingDatafromBin->baseTiling.finalSmallTileNum = 1;
    tilingDatafromBin->baseTiling.bigTailDataNum = 8192;
    tilingDatafromBin->baseTiling.smallTailDataNum = 8192;
    tilingDatafromBin->baseTiling.tailBlockNum = 0;
    tilingDatafromBin->alpha = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);

    auto elu_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_test, test_case_fp16_custom_alpha)
{
    size_t inputXSize = 32 * 64 * sizeof(half);
    size_t outputYSize = 32 * 64 * sizeof(half);
    size_t tiling_data_size = sizeof(EluTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);

    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.totalDataNum = 32 * 64;
    tilingDatafromBin->baseTiling.tileDataNum = 2048;
    tilingDatafromBin->baseTiling.bigCoreDataNum = 2048;
    tilingDatafromBin->baseTiling.smallCoreDataNum = 2048;
    tilingDatafromBin->baseTiling.finalBigTileNum = 1;
    tilingDatafromBin->baseTiling.finalSmallTileNum = 1;
    tilingDatafromBin->baseTiling.bigTailDataNum = 2048;
    tilingDatafromBin->baseTiling.smallTailDataNum = 2048;
    tilingDatafromBin->baseTiling.tailBlockNum = 0;
    tilingDatafromBin->alpha = 0.2f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);

    auto elu_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_test, test_case_bf16_default_alpha)
{
    size_t inputXSize = 64 * 128 * sizeof(bfloat16_t);
    size_t outputYSize = 64 * 128 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(EluTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);

    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.totalDataNum = 64 * 128;
    tilingDatafromBin->baseTiling.tileDataNum = 8192;
    tilingDatafromBin->baseTiling.bigCoreDataNum = 8192;
    tilingDatafromBin->baseTiling.smallCoreDataNum = 8192;
    tilingDatafromBin->baseTiling.finalBigTileNum = 1;
    tilingDatafromBin->baseTiling.finalSmallTileNum = 1;
    tilingDatafromBin->baseTiling.bigTailDataNum = 8192;
    tilingDatafromBin->baseTiling.smallTailDataNum = 8192;
    tilingDatafromBin->baseTiling.tailBlockNum = 0;
    tilingDatafromBin->alpha = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(101);

    auto elu_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_test, test_case_fp16_custom_attr)
{
    size_t inputXSize = 128 * 64 * sizeof(half);
    size_t outputYSize = 128 * 64 * sizeof(half);
    size_t tiling_data_size = sizeof(EluTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluTilingData* tilingDatafromBin = reinterpret_cast<EluTilingData*>(tiling);

    tilingDatafromBin->baseTiling.blockNum = 2;
    tilingDatafromBin->baseTiling.totalDataNum = 128 * 64;
    tilingDatafromBin->baseTiling.tileDataNum = 4096;
    tilingDatafromBin->baseTiling.bigCoreDataNum = 4096;
    tilingDatafromBin->baseTiling.smallCoreDataNum = 4096;
    tilingDatafromBin->baseTiling.finalBigTileNum = 1;
    tilingDatafromBin->baseTiling.finalSmallTileNum = 1;
    tilingDatafromBin->baseTiling.bigTailDataNum = 4096;
    tilingDatafromBin->baseTiling.smallTailDataNum = 4096;
    tilingDatafromBin->baseTiling.tailBlockNum = 0;
    tilingDatafromBin->alpha = 0.1f;
    tilingDatafromBin->scale = 0.2f;
    tilingDatafromBin->inputScale = 0.3f;

    ICPU_SET_TILING_KEY(101);

    auto elu_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}