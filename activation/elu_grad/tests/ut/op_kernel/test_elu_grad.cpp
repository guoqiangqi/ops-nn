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
 * \file test_elu_grad.cpp
 * \brief elu_grad kernel unit test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void elu_grad(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

struct EleBaseTilingDataV2Test {
    uint32_t totalLength;
    uint32_t tileLength;
};

class elu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_grad_test TearDown\n" << endl;
    }
};

TEST_F(elu_grad_test, test_case_fp16)
{
    size_t gradsSize = 128 * 256 * sizeof(half);
    size_t activationsSize = 128 * 256 * sizeof(half);
    size_t ySize = 128 * 256 * sizeof(half);
    size_t tiling_data_size = sizeof(EleBaseTilingDataV2Test);
    uint32_t blockDim = 2;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);

    tilingDatafromBin->totalLength = 128 * 256;
    tilingDatafromBin->tileLength = 16384;

    ICPU_SET_TILING_KEY(1, 1);

    auto elu_grad_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_test, test_case_fp32)
{
    size_t gradsSize = 64 * 128 * sizeof(float);
    size_t activationsSize = 64 * 128 * sizeof(float);
    size_t ySize = 64 * 128 * sizeof(float);
    size_t tiling_data_size = sizeof(EleBaseTilingDataV2Test);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);

    tilingDatafromBin->totalLength = 64 * 128;
    tilingDatafromBin->tileLength = 8192;

    ICPU_SET_TILING_KEY(1, 3);

    auto elu_grad_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_test, test_case_bf16)
{
    size_t gradsSize = 64 * 128 * sizeof(bfloat16_t);
    size_t activationsSize = 64 * 128 * sizeof(bfloat16_t);
    size_t ySize = 64 * 128 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(EleBaseTilingDataV2Test);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EleBaseTilingDataV2Test* tilingDatafromBin = reinterpret_cast<EleBaseTilingDataV2Test*>(tiling);

    tilingDatafromBin->totalLength = 64 * 128;
    tilingDatafromBin->tileLength = 8192;

    ICPU_SET_TILING_KEY(1, 2);

    auto elu_grad_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}