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
 * \brief quantize kernel ut test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/quantize_tilingdata.h"
#include "../../../op_kernel/arch35/quantize_tpl_def.h"
#include <cstdint>

#define __CCE_AICORE__ 220
#include "../../../op_kernel/quantize_apt.cpp"

using namespace std;

extern "C" __global__ __aicore__ void quantize(GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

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

TEST_F(quantize_test, test_case_per_tensor_no_offset)
{
    size_t inputXSize = 1024 * sizeof(half);
    size_t scalesSize = sizeof(float);
    size_t zeroPointsSize = sizeof(float);
    size_t outputYSize = 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesSize);
    uint8_t* zero_points = nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingData->numCore = 1;
    tilingData->blockAxis = 0;
    tilingData->ubAxis = 0;
    tilingData->dim0 = 1024;
    tilingData->dim1 = 1;
    tilingData->dim2 = 1;
    tilingData->blockUnion = 1;
    tilingData->blockFactor = 1024;
    tilingData->blockTailFactor = 0;
    tilingData->baseN = 1024;
    tilingData->baseLen = 1024;
    tilingData->hasZeroPoint = 0;
    tilingData->axis = 0;
    tilingData->roundMode = 0;
    tilingData->sqrtMode = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto quantize_kernel = [](GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::quantize<TPL_PER_TENSOR, TPL_NONE, TPL_DIV_MODE_DIV, TPL_ROUND_MODE_NONE, TPL_NO_SQRT_MODE>(x, scales, zero_points, y, workSpace, tiling);
    };
    ICPU_RUN_KF(quantize_kernel, blockDim, x, scales, zero_points, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(quantize_test, test_case_per_channel_no_offset)
{
    size_t inputXSize = 4 * 1024 * sizeof(half);
    size_t scalesSize = 4 * sizeof(float);
    size_t zeroPointsSize = 4 * sizeof(float);
    size_t outputYSize = 4 * 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 4;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesSize);
    uint8_t* zero_points = nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingData->numCore = 4;
    tilingData->blockAxis = 0;
    tilingData->ubAxis = 1;
    tilingData->dim0 = 4;
    tilingData->dim1 = 1024;
    tilingData->dim2 = 1;
    tilingData->blockUnion = 1;
    tilingData->blockFactor = 1;
    tilingData->blockTailFactor = 1;
    tilingData->baseN = 1024;
    tilingData->baseLen = 1024;
    tilingData->hasZeroPoint = 0;
    tilingData->axis = 0;
    tilingData->roundMode = 0;
    tilingData->sqrtMode = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto quantize_kernel = [](GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::quantize<TPL_PER_CHANNEL, TPL_NONE, TPL_DIV_MODE_DIV, TPL_ROUND_MODE_NONE, TPL_NO_SQRT_MODE>(x, scales, zero_points, y, workSpace, tiling);
    };
    ICPU_RUN_KF(quantize_kernel, blockDim, x, scales, zero_points, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(quantize_test, test_case_per_tensor_with_zero_point)
{
    size_t inputXSize = 2048 * sizeof(half);
    size_t scalesSize = sizeof(float);
    size_t zeroPointsSize = sizeof(int8_t);
    size_t outputYSize = 2048 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesSize);
    uint8_t* zero_points = (uint8_t*)AscendC::GmAlloc(zeroPointsSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingData->numCore = 1;
    tilingData->blockAxis = 0;
    tilingData->ubAxis = 0;
    tilingData->dim0 = 2048;
    tilingData->dim1 = 1;
    tilingData->dim2 = 1;
    tilingData->blockUnion = 1;
    tilingData->blockFactor = 2048;
    tilingData->blockTailFactor = 0;
    tilingData->baseN = 2048;
    tilingData->baseLen = 2048;
    tilingData->hasZeroPoint = 1;
    tilingData->axis = 0;
    tilingData->roundMode = 1;
    tilingData->sqrtMode = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto quantize_kernel = [](GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::quantize<TPL_PER_TENSOR, TPL_INT8, TPL_DIV_MODE_DIV, TPL_ROUND_MODE_ROUND, TPL_NO_SQRT_MODE>(x, scales, zero_points, y, workSpace, tiling);
    };
    ICPU_RUN_KF(quantize_kernel, blockDim, x, scales, zero_points, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zero_points);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(quantize_test, test_case_per_head_no_offset)
{
    size_t inputXSize = 8 * 128 * 1024 * sizeof(half);
    size_t scalesSize = 8 * sizeof(float);
    size_t zeroPointsSize = 8 * sizeof(float);
    size_t outputYSize = 8 * 128 * 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(QuantizeTilingData);
    uint32_t blockDim = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesSize);
    uint8_t* zero_points = nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);

    tilingData->numCore = 8;
    tilingData->blockAxis = 0;
    tilingData->ubAxis = 2;
    tilingData->dim0 = 8;
    tilingData->dim1 = 128;
    tilingData->dim2 = 1024;
    tilingData->blockUnion = 1;
    tilingData->blockFactor = 1;
    tilingData->blockTailFactor = 1;
    tilingData->baseN = 1024;
    tilingData->baseLen = 128 * 1024;
    tilingData->hasZeroPoint = 0;
    tilingData->axis = 0;
    tilingData->roundMode = 0;
    tilingData->sqrtMode = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto quantize_kernel = [](GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::quantize<TPL_PER_HEAD, TPL_NONE, TPL_DIV_MODE_DIV, TPL_ROUND_MODE_NONE, TPL_NO_SQRT_MODE>(x, scales, zero_points, y, workSpace, tiling);
    };
    ICPU_RUN_KF(quantize_kernel, blockDim, x, scales, zero_points, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}