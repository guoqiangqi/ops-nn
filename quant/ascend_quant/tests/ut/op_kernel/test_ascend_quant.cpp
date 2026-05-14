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
 * \file test_ascend_quant.cpp
 * \brief ascend_quant kernel ut test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/ascend_quant_tilingdata.h"
#include <cstdint>

#define __CCE_AICORE__ 220
#include "../../../op_kernel/ascend_quant_apt.cpp"

using namespace std;

extern "C" __global__ __aicore__ void ascend_quant(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class ascend_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ascend_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "ascend_quant_test TearDown\n" << endl;
    }
};

TEST_F(ascend_quant_test, test_case_round_mode_0)
{
    size_t inputXSize = 1024 * sizeof(half);
    size_t outputYSize = 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(AscendQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendQuantTilingData* tilingData = reinterpret_cast<AscendQuantTilingData*>(tiling);

    tilingData->numCore = 1;
    tilingData->dim0 = 1024;
    tilingData->blockFactor = 1024;
    tilingData->blockTailFactor = 0;
    tilingData->baseLen = 1024;
    tilingData->roundMode = 0;
    tilingData->scale = 1.0f;
    tilingData->offset = 0.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto ascend_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::ascend_quant<0, 0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(ascend_quant_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(ascend_quant_test, test_case_round_mode_1)
{
    size_t inputXSize = 2048 * sizeof(half);
    size_t outputYSize = 2048 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(AscendQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendQuantTilingData* tilingData = reinterpret_cast<AscendQuantTilingData*>(tiling);

    tilingData->numCore = 1;
    tilingData->dim0 = 2048;
    tilingData->blockFactor = 2048;
    tilingData->blockTailFactor = 0;
    tilingData->baseLen = 2048;
    tilingData->roundMode = 1;
    tilingData->scale = 2.0f;
    tilingData->offset = 128.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto ascend_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::ascend_quant<1, 0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(ascend_quant_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(ascend_quant_test, test_case_large_shape)
{
    size_t inputXSize = 4096 * sizeof(half);
    size_t outputYSize = 4096 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(AscendQuantTilingData);
    uint32_t blockDim = 4;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendQuantTilingData* tilingData = reinterpret_cast<AscendQuantTilingData*>(tiling);

    tilingData->numCore = 4;
    tilingData->dim0 = 4096;
    tilingData->blockFactor = 1024;
    tilingData->blockTailFactor = 1024;
    tilingData->baseLen = 1024;
    tilingData->roundMode = 0;
    tilingData->scale = 1.0f;
    tilingData->offset = 0.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto ascend_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::ascend_quant<0, 0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(ascend_quant_kernel, blockDim, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}