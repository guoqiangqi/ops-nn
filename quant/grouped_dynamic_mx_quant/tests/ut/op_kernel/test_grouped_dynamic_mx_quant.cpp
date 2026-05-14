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
 * \file test_grouped_dynamic_mx_quant.cpp
 * \brief grouped_dynamic_mx_quant kernel ut test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/grouped_dynamic_mx_quant_tilingdata.h"
#include <cstdint>

#define __CCE_AICORE__ 220
#include "../../../op_kernel/grouped_dynamic_mx_quant.cpp"

using namespace std;

extern "C" __global__ __aicore__ void grouped_dynamic_mx_quant(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling);

class grouped_dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "grouped_dynamic_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "grouped_dynamic_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(grouped_dynamic_mx_quant_test, test_case_mode_0)
{
    size_t inputXSize = 8 * 1024 * sizeof(half);
    size_t outputYSize = 8 * 1024 * sizeof(int8_t);
    size_t mxScaleSize = 8 * 32 * sizeof(int8_t);
    size_t groupIndexSize = 8 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    GroupedDynamicMxQuantTilingData* tilingData = reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 8;
    tilingData->usedCoreNum = 8;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->uo = 1;
    tilingData->maxUbCol = 1024;
    tilingData->ubFactor = 1024;
    tilingData->tailUbFactor = 1024;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->preAxisSize = 1024;
    tilingData->postAxisSize = 8;
    tilingData->dstTypeMax = 0.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto grouped_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_mode_1)
{
    size_t inputXSize = 16 * 2048 * sizeof(half);
    size_t outputYSize = 16 * 2048 * sizeof(int8_t);
    size_t mxScaleSize = 16 * 64 * sizeof(int8_t);
    size_t groupIndexSize = 16 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 16;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    GroupedDynamicMxQuantTilingData* tilingData = reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 16;
    tilingData->usedCoreNum = 16;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->uo = 1;
    tilingData->maxUbCol = 2048;
    tilingData->ubFactor = 2048;
    tilingData->tailUbFactor = 2048;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 1;
    tilingData->preAxisSize = 2048;
    tilingData->postAxisSize = 16;
    tilingData->dstTypeMax = 0.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto grouped_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<1>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_large_shape)
{
    size_t inputXSize = 32 * 4096 * sizeof(half);
    size_t outputYSize = 32 * 4096 * sizeof(int8_t);
    size_t mxScaleSize = 32 * 128 * sizeof(int8_t);
    size_t groupIndexSize = 32 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 32;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    GroupedDynamicMxQuantTilingData* tilingData = reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 32;
    tilingData->usedCoreNum = 32;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->uo = 1;
    tilingData->maxUbCol = 4096;
    tilingData->ubFactor = 4096;
    tilingData->tailUbFactor = 4096;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->preAxisSize = 4096;
    tilingData->postAxisSize = 32;
    tilingData->dstTypeMax = 0.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    
    auto grouped_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}