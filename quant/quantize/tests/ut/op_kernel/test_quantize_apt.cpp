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
 * \file test_quantize.cpp
 * \brief quantize kernel unit test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "quantize_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void quantize(
    GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class quantize_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "quantize_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "quantize_test TearDown\n" << endl;
    }
};

TEST_F(quantize_test, test_case_per_tensor_fp32_to_int32)
{
    size_t xByteSize = 16 * sizeof(float);
    size_t scalesByteSize = 1 * sizeof(float);
    size_t zeroPointsByteSize = 1 * sizeof(int32_t);
    size_t yByteSize = 16 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 1;
    tilingDatafromBin->blockAxis = 1;
    tilingDatafromBin->ubAxis = 1;
    tilingDatafromBin->dim0 = 1;
    tilingDatafromBin->dim1 = 16;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 16;
    tilingDatafromBin->blockTailFactor = 16;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 16;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 0;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(1001);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_tensor_fp16_to_int8)
{
    size_t xByteSize = 32 * sizeof(half);
    size_t scalesByteSize = 1 * sizeof(float);
    size_t zeroPointsByteSize = 1 * sizeof(int8_t);
    size_t yByteSize = 32 * sizeof(int8_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 1;
    tilingDatafromBin->blockAxis = 1;
    tilingDatafromBin->ubAxis = 1;
    tilingDatafromBin->dim0 = 1;
    tilingDatafromBin->dim1 = 32;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 32;
    tilingDatafromBin->blockTailFactor = 32;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 32;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 0;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(1002);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_channel_fp32_to_int32)
{
    size_t xByteSize = 2 * 64 * sizeof(float);
    size_t scalesByteSize = 64 * sizeof(float);
    size_t zeroPointsByteSize = 64 * sizeof(int32_t);
    size_t yByteSize = 2 * 64 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 1;
    tilingDatafromBin->blockAxis = 1;
    tilingDatafromBin->ubAxis = 0;
    tilingDatafromBin->dim0 = 2;
    tilingDatafromBin->dim1 = 64;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 64;
    tilingDatafromBin->blockTailFactor = 64;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 64;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 1;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(2001);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_channel_fp16_to_int8)
{
    size_t xByteSize = 2 * 128 * sizeof(half);
    size_t scalesByteSize = 128 * sizeof(float);
    size_t zeroPointsByteSize = 128 * sizeof(int8_t);
    size_t yByteSize = 2 * 128 * sizeof(int8_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 2;
    tilingDatafromBin->blockAxis = 1;
    tilingDatafromBin->ubAxis = 0;
    tilingDatafromBin->dim0 = 2;
    tilingDatafromBin->dim1 = 128;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 64;
    tilingDatafromBin->blockTailFactor = 64;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 64;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 1;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_TRUNC;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(2002);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_head_fp32_to_int32)
{
    size_t xByteSize = 8 * 2 * 32 * sizeof(float);
    size_t scalesByteSize = 8 * sizeof(float);
    size_t zeroPointsByteSize = 8 * sizeof(int32_t);
    size_t yByteSize = 8 * 2 * 32 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 2;
    tilingDatafromBin->blockAxis = 0;
    tilingDatafromBin->ubAxis = 1;
    tilingDatafromBin->dim0 = 8;
    tilingDatafromBin->dim1 = 2 * 32;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 4;
    tilingDatafromBin->blockTailFactor = 4;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 64;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 0;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(3001);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_tensor_no_zero_point)
{
    size_t xByteSize = 64 * sizeof(float);
    size_t scalesByteSize = 1 * sizeof(float);
    size_t yByteSize = 64 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 1;
    tilingDatafromBin->blockAxis = 1;
    tilingDatafromBin->ubAxis = 1;
    tilingDatafromBin->dim0 = 1;
    tilingDatafromBin->dim1 = 64;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 64;
    tilingDatafromBin->blockTailFactor = 64;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 64;
    tilingDatafromBin->hasZeroPoint = 0;
    tilingDatafromBin->axis = 0;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(1003);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_per_channel_no_zero_point)
{
    size_t xByteSize = 4 * 128 * sizeof(float);
    size_t scalesByteSize = 128 * sizeof(float);
    size_t yByteSize = 4 * 128 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 2;
    tilingDatafromBin->blockAxis = 0;
    tilingDatafromBin->ubAxis = 0;
    tilingDatafromBin->dim0 = 4;
    tilingDatafromBin->dim1 = 128;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 2;
    tilingDatafromBin->blockTailFactor = 2;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 64;
    tilingDatafromBin->hasZeroPoint = 0;
    tilingDatafromBin->axis = 1;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_FLOOR;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(2003);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(quantize_test, test_case_large_shape)
{
    size_t xByteSize = 64 * 1024 * sizeof(float);
    size_t scalesByteSize = 1024 * sizeof(float);
    size_t zeroPointsByteSize = 1024 * sizeof(int32_t);
    size_t yByteSize = 64 * 1024 * sizeof(int32_t);

    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    QuantizeTilingData* tilingDatafromBin = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingDatafromBin->numCore = 8;
    tilingDatafromBin->blockAxis = 0;
    tilingDatafromBin->ubAxis = 0;
    tilingDatafromBin->dim0 = 64;
    tilingDatafromBin->dim1 = 1024;
    tilingDatafromBin->dim2 = 1;
    tilingDatafromBin->blockUnion = 1;
    tilingDatafromBin->blockFactor = 8;
    tilingDatafromBin->blockTailFactor = 8;
    tilingDatafromBin->baseN = 1;
    tilingDatafromBin->baseLen = 256;
    tilingDatafromBin->hasZeroPoint = 1;
    tilingDatafromBin->axis = 1;
    tilingDatafromBin->roundMode = TPL_ROUND_MODE_ROUND;
    tilingDatafromBin->sqrtMode = TPL_NO_SQRT_MODE;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(4001);
    ICPU_RUN_KF(quantize, blockDim, x, scales, zero_points, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}