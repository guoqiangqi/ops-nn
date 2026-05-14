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
 * \file test_dynamic_mx_quant.cpp
 * \brief dynamic_mx_quant kernel ut test
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/dynamic_mx_quant_tilingdata.h"
#include <cstdint>

#define __CCE_AICORE__ 220
#include "../../../op_kernel/dynamic_mx_quant.cpp"

using namespace std;

extern "C" __global__ __aicore__ void dynamic_mx_quant(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling);

class dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "dynamic_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "dynamic_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(dynamic_mx_quant_test, test_case_tail_axis_100)
{
    size_t inputXSize = 128 * 1024 * sizeof(half);
    size_t outputYSize = 128 * 1024 * sizeof(int8_t);
    size_t mxScaleSize = 128 * 32 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 48;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    DynamicMxQuantTilingData* tilingData = reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 48;
    tilingData->usedCoreNum = 48;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->ubDim = 0;
    tilingData->uo = 1;
    tilingData->ubFactor = 1024;
    tilingData->tailUbFactor = 1024;
    tilingData->roundMode = 0;
    tilingData->dstType = 0;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->blockSizeNumInAxis = 32;
    tilingData->tailBlockSize = 0;
    tilingData->isPad = 0;
    tilingData->isTailAxis = 1;
    tilingData->preAxisSize = 128;
    tilingData->postAxisSize = 1024;
    tilingData->mxScaleSize = 128 * 32;
    tilingData->tilingKey = 100;
    tilingData->calcMode = 0;
    tilingData->subNumForScale = 127;
    tilingData->subNumForFP16Scale = 15;
    tilingData->dstTypeMax = 127.0f;
    tilingData->invDstTypeMax = 1.0f / 127.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(100);
    ICPU_RUN_KF(dynamic_mx_quant, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_not_tail_axis_110)
{
    size_t inputXSize = 128 * 1024 * sizeof(half);
    size_t outputYSize = 128 * 1024 * sizeof(int8_t);
    size_t mxScaleSize = 32 * 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 48;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    DynamicMxQuantTilingData* tilingData = reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 48;
    tilingData->usedCoreNum = 48;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->ubDim = 0;
    tilingData->uo = 1;
    tilingData->ubFactor = 1024;
    tilingData->tailUbFactor = 1024;
    tilingData->roundMode = 0;
    tilingData->dstType = 0;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->blockSizeNumInAxis = 32;
    tilingData->tailBlockSize = 0;
    tilingData->isPad = 0;
    tilingData->isTailAxis = 0;
    tilingData->preAxisSize = 32;
    tilingData->postAxisSize = 128 * 1024 / 32;
    tilingData->mxScaleSize = 32 * 1024;
    tilingData->tilingKey = 110;
    tilingData->calcMode = 0;
    tilingData->subNumForScale = 127;
    tilingData->subNumForFP16Scale = 15;
    tilingData->dstTypeMax = 127.0f;
    tilingData->invDstTypeMax = 1.0f / 127.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(110);
    ICPU_RUN_KF(dynamic_mx_quant, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_small_tail_axis_120)
{
    size_t inputXSize = 64 * 512 * sizeof(half);
    size_t outputYSize = 64 * 512 * sizeof(int8_t);
    size_t mxScaleSize = 64 * 16 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 16;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    DynamicMxQuantTilingData* tilingData = reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 16;
    tilingData->usedCoreNum = 16;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 1;
    tilingData->ubDim = 0;
    tilingData->uo = 1;
    tilingData->ubFactor = 512;
    tilingData->tailUbFactor = 512;
    tilingData->roundMode = 0;
    tilingData->dstType = 0;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->blockSizeNumInAxis = 16;
    tilingData->tailBlockSize = 0;
    tilingData->isPad = 0;
    tilingData->isTailAxis = 0;
    tilingData->preAxisSize = 64;
    tilingData->postAxisSize = 512;
    tilingData->mxScaleSize = 64 * 16;
    tilingData->tilingKey = 120;
    tilingData->calcMode = 0;
    tilingData->subNumForScale = 127;
    tilingData->subNumForFP16Scale = 15;
    tilingData->dstTypeMax = 127.0f;
    tilingData->invDstTypeMax = 1.0f / 127.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(120);
    ICPU_RUN_KF(dynamic_mx_quant, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}