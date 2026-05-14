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

extern "C" __global__ __aicore__ void dynamic_mx_quant(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling);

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

TEST_F(dynamic_mx_quant_test, test_case_tail_axis_tilingKey100)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 128 * 8 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingData = reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 0;
    tilingData->ubDim = 128;
    tilingData->uo = 1;
    tilingData->ubFactor = 256;
    tilingData->tailUbFactor = 256;
    tilingData->roundMode = 4;
    tilingData->dstType = 35;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->blockSizeNumInAxis = 8;
    tilingData->tailBlockSize = 0;
    tilingData->isPad = 0;
    tilingData->isTailAxis = 1;
    tilingData->preAxisSize = 128;
    tilingData->postAxisSize = 1;
    tilingData->mxScaleSize = mxScaleSize;
    tilingData->tilingKey = 100;
    tilingData->calcMode = 0;
    tilingData->subNumForScale = 0;
    tilingData->subNumForFP16Scale = 0;
    tilingData->dstTypeMax = 0.0f;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(100);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_not_tail_axis_tilingKey110)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 4 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingData = reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 0;
    tilingData->ubDim = 256;
    tilingData->uo = 1;
    tilingData->ubFactor = 128;
    tilingData->tailUbFactor = 128;
    tilingData->roundMode = 4;
    tilingData->dstType = 35;
    tilingData->blockSize = 32;
    tilingData->scaleAlg = 0;
    tilingData->blockSizeNumInAxis = 4;
    tilingData->tailBlockSize = 0;
    tilingData->isPad = 0;
    tilingData->isTailAxis = 0;
    tilingData->preAxisSize = 256;
    tilingData->postAxisSize = 128;
    tilingData->mxScaleSize = mxScaleSize;
    tilingData->tilingKey = 110;
    tilingData->calcMode = 0;
    tilingData->subNumForScale = 0;
    tilingData->subNumForFP16Scale = 0;
    tilingData->dstTypeMax = 0.0f;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(110);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_tail_axis_block32_scaleAlg0)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 128 * 8 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTailAxisTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTailAxisTilingData* tilingData = reinterpret_cast<DynamicMxQuantTailAxisTilingData*>(tiling);

    tilingData->tilingKey = 10;
    tilingData->ubSize = 1024 * 1024;
    tilingData->roundMode = 4;
    tilingData->blockSize = 32;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 2;
    tilingData->rowNum = 128;
    tilingData->colNum = 256;
    tilingData->colNormalBlockNum = 8;
    tilingData->colTailLen = 0;
    tilingData->rowNormalBlockNum = 64;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 256;
    tilingData->dstTypeMax = 0.0f;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(10);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_tail_axis_block32_scaleAlg1)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 128 * 8 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTailAxisTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTailAxisTilingData* tilingData = reinterpret_cast<DynamicMxQuantTailAxisTilingData*>(tiling);

    tilingData->tilingKey = 11;
    tilingData->ubSize = 1024 * 1024;
    tilingData->roundMode = 4;
    tilingData->blockSize = 32;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 2;
    tilingData->rowNum = 128;
    tilingData->colNum = 256;
    tilingData->colNormalBlockNum = 8;
    tilingData->colTailLen = 0;
    tilingData->rowNormalBlockNum = 64;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 256;
    tilingData->dstTypeMax = 0.0f;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(11);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_tail_axis_block32_scaleAlg2)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 128 * 8 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTailAxisTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTailAxisTilingData* tilingData = reinterpret_cast<DynamicMxQuantTailAxisTilingData*>(tiling);

    tilingData->tilingKey = 12;
    tilingData->ubSize = 1024 * 1024;
    tilingData->roundMode = 4;
    tilingData->blockSize = 32;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 2;
    tilingData->rowNum = 128;
    tilingData->colNum = 256;
    tilingData->colNormalBlockNum = 8;
    tilingData->colTailLen = 0;
    tilingData->rowNormalBlockNum = 64;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 256;
    tilingData->dstTypeMax = 6.0f;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(12);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_optimize_small_tail_round_mode0)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 4 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuant4OptimizeTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuant4OptimizeTilingData* tilingData = reinterpret_cast<DynamicMxQuant4OptimizeTilingData*>(tiling);

    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->blockSize = 32;
    tilingData->isPad = 0;
    tilingData->tailBlockSize = 0;
    tilingData->tilingKey = 10000;
    tilingData->quantAxisSize = 128;
    tilingData->postAxisSize = 256;
    tilingData->nAlignSize = 256;
    tilingData->mAlignBlockCount = 4;
    tilingData->nAlignBlockCount = 8;
    tilingData->mAlignGroupCount = 2;
    tilingData->quantAxisIsOdd = 0;
    tilingData->totalGroupNum = 16;
    tilingData->groupPerUb = 4;
    tilingData->totalBlockNum = 32;
    tilingData->blockNumPerTask = 16;
    tilingData->totalTaskNum = 2;
    tilingData->loopNumPerHeadCore = 1;
    tilingData->loopNumPerTailCore = 0;
    tilingData->needPadPostAxis = 0;
    tilingData->ubRowLen = 256;
    tilingData->ubRowLenTail = 256;
    tilingData->ubRowCount = 128;
    tilingData->ubRowCountTail = 128;
    tilingData->blockCountPerBatch = 8;
    tilingData->scaleRowCountPerBatch = 4;
    tilingData->subNumForScale = 0;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(10000);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_mx_quant_test, test_case_optimize_large_tail_round_mode0)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputYSize = 128 * 256 * sizeof(int8_t);
    size_t mxScaleSize = 4 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuant4OptimizeTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(mxScaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuant4OptimizeTilingData* tilingData = reinterpret_cast<DynamicMxQuant4OptimizeTilingData*>(tiling);

    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 2;
    tilingData->blockSize = 32;
    tilingData->isPad = 0;
    tilingData->tailBlockSize = 0;
    tilingData->tilingKey = 20000;
    tilingData->quantAxisSize = 128;
    tilingData->postAxisSize = 256;
    tilingData->nAlignSize = 256;
    tilingData->mAlignBlockCount = 4;
    tilingData->nAlignBlockCount = 8;
    tilingData->mAlignGroupCount = 2;
    tilingData->quantAxisIsOdd = 0;
    tilingData->totalGroupNum = 16;
    tilingData->groupPerUb = 4;
    tilingData->totalBlockNum = 32;
    tilingData->blockNumPerTask = 16;
    tilingData->totalTaskNum = 2;
    tilingData->loopNumPerHeadCore = 1;
    tilingData->loopNumPerTailCore = 0;
    tilingData->needPadPostAxis = 0;
    tilingData->ubRowLen = 256;
    tilingData->ubRowLenTail = 256;
    tilingData->ubRowCount = 128;
    tilingData->ubRowCountTail = 128;
    tilingData->blockCountPerBatch = 8;
    tilingData->scaleRowCountPerBatch = 4;
    tilingData->subNumForScale = 0;
    tilingData->invDstTypeMax = 1.0f / 6.0f;

    ICPU_SET_TILING_KEY(20000);

    auto kernel_func = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}