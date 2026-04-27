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
 * \file test_elu_grad_v2.cpp
 * \brief elu_grad_v2 kernel unit test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/elu_grad_v2_tiling_struct.h"
#include <cstdint>

using namespace std;
using namespace EluGradV2Ns;

extern "C" __global__ __aicore__ void elu_grad_v2(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class elu_grad_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad_v2_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_grad_v2_test TearDown\n" << endl;
    }
};

TEST_F(elu_grad_v2_test, test_case_fp16_default_alpha)
{
    size_t gradsSize = 128 * 256 * sizeof(half);
    size_t activationsSize = 128 * 256 * sizeof(half);
    size_t ySize = 128 * 256 * sizeof(half);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 2;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 128 * 256;
    tilingDatafromBin->baseTiling.tileLength = 16384;
    tilingDatafromBin->negcoef = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 1);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp32_default_alpha)
{
    size_t gradsSize = 64 * 128 * sizeof(float);
    size_t activationsSize = 64 * 128 * sizeof(float);
    size_t ySize = 64 * 128 * sizeof(float);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 64 * 128;
    tilingDatafromBin->baseTiling.tileLength = 8192;
    tilingDatafromBin->negcoef = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 3);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp16_custom_alpha)
{
    size_t gradsSize = 32 * 64 * sizeof(half);
    size_t activationsSize = 32 * 64 * sizeof(half);
    size_t ySize = 32 * 64 * sizeof(half);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 32 * 64;
    tilingDatafromBin->baseTiling.tileLength = 2048;
    tilingDatafromBin->negcoef = 0.2f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 1);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_bf16_default_alpha)
{
    size_t gradsSize = 64 * 128 * sizeof(bfloat16_t);
    size_t activationsSize = 64 * 128 * sizeof(bfloat16_t);
    size_t ySize = 64 * 128 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 64 * 128;
    tilingDatafromBin->baseTiling.tileLength = 8192;
    tilingDatafromBin->negcoef = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 2);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp16_custom_attr)
{
    size_t gradsSize = 128 * 64 * sizeof(half);
    size_t activationsSize = 128 * 64 * sizeof(half);
    size_t ySize = 128 * 64 * sizeof(half);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 2;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 128 * 64;
    tilingDatafromBin->baseTiling.tileLength = 4096;
    tilingDatafromBin->negcoef = 0.1f;
    tilingDatafromBin->scale = 0.2f;
    tilingDatafromBin->inputScale = 0.3f;

    ICPU_SET_TILING_KEY(1, 1);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp16_no_result)
{
    size_t gradsSize = 64 * 128 * sizeof(half);
    size_t activationsSize = 64 * 128 * sizeof(half);
    size_t ySize = 64 * 128 * sizeof(half);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 64 * 128;
    tilingDatafromBin->baseTiling.tileLength = 8192;
    tilingDatafromBin->negcoef = 1.0f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 4);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp32_no_result)
{
    size_t gradsSize = 32 * 64 * sizeof(float);
    size_t activationsSize = 32 * 64 * sizeof(float);
    size_t ySize = 32 * 64 * sizeof(float);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);
    uint32_t blockDim = 1;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalLength = 32 * 64;
    tilingDatafromBin->baseTiling.tileLength = 2048;
    tilingDatafromBin->negcoef = 0.5f;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->inputScale = 1.0f;

    ICPU_SET_TILING_KEY(1, 6);

    auto elu_grad_v2_kernel = [](GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::elu_grad_v2(grads, activations, y, workSpace, tiling);
    };
    ICPU_RUN_KF(elu_grad_v2_kernel, blockDim, grads, activations, y, workSpace, tiling);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}