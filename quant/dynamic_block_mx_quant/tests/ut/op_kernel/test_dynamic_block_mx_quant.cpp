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
 * \file test_dynamic_block_mx_quant.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/dynamic_block_mx_quant.cpp"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void dynamic_block_mx_quant(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workspace, GM_ADDR tiling);

class dynamic_block_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "dynamic_block_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "dynamic_block_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(dynamic_block_mx_quant_test, test_case_100)
{
    size_t inputXSize = 256 * 256 * sizeof(half);
    size_t outputYSize = 256 * 256 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingDatafromBin = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 4;
    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 64;
    tilingDatafromBin->ubSize = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 0;
    tilingDatafromBin->blockSizeRow = 32;
    tilingDatafromBin->blockSizeCol = 32;
    tilingDatafromBin->batchNum = 1;
    tilingDatafromBin->rowNum = 256;
    tilingDatafromBin->colNum = 256;
    tilingDatafromBin->singleBatchRowBlockLoopNum = 1;
    tilingDatafromBin->rowBlockLoopNum = 8;
    tilingDatafromBin->colBlockLoopNum = 8;
    tilingDatafromBin->rowUbBlockLoopNum = 1;
    tilingDatafromBin->colUbBlockLoopNum = 1;
    tilingDatafromBin->rowUbFactor = 1;
    tilingDatafromBin->colUbFactor = 1;
    tilingDatafromBin->rowTileNum = 8;
    tilingDatafromBin->colTileNum = 8;
    tilingDatafromBin->normalCoreRowTileNum = 8;
    tilingDatafromBin->normalCoreColTileNum = 8;
    tilingDatafromBin->tailCoreRowTileNum = 0;
    tilingDatafromBin->tailCoreColTileNum = 0;
    tilingDatafromBin->rowNormalCoreNum = 8;
    tilingDatafromBin->colNormalCoreNum = 8;
    tilingDatafromBin->rowTailCoreNum = 0;
    tilingDatafromBin->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto dynamic_block_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(
        dynamic_block_mx_quant_kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_block_mx_quant_test, test_small_size_64x64)
{
    size_t inputXSize = 64 * 64 * sizeof(half);
    size_t outputYSize = 64 * 64 * sizeof(int8_t);
    size_t mxScale1Size = 64 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 64 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 512;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 16;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 16;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_non_aligned_size_128x200)
{
    size_t inputXSize = 128 * 200 * sizeof(half);
    size_t outputYSize = 128 * 200 * sizeof(int8_t);
    size_t mxScale1Size = 128 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 200 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 128;
    tilingData->colNum = 200;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 8;
    tilingData->rowUbBlockLoopNum = 2;
    tilingData->colUbBlockLoopNum = 4;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 2;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_large_size_512x512)
{
    size_t inputXSize = 512 * 512 * sizeof(half);
    size_t outputYSize = 512 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 512 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 8;
    tilingData->usedCoreNum = 8;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 512;
    tilingData->colNum = 512;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 16;
    tilingData->colBlockLoopNum = 16;
    tilingData->rowUbBlockLoopNum = 2;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 2;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 2;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_batch_size_2x256x256)
{
    size_t inputXSize = 2 * 256 * 256 * sizeof(half);
    size_t outputYSize = 2 * 256 * 256 * sizeof(int8_t);
    size_t mxScale1Size = 2 * 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 2;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 8;
    tilingData->rowUbBlockLoopNum = 2;
    tilingData->colUbBlockLoopNum = 4;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_single_core_256x256)
{
    size_t inputXSize = 256 * 256 * sizeof(half);
    size_t outputYSize = 256 * 256 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 8;
    tilingData->rowUbBlockLoopNum = 4;
    tilingData->colUbBlockLoopNum = 4;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 8;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 1;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax0)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 0.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 512;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 16;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 16;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax6)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 6.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 512;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 16;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 16;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax7)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 7.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 512;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 16;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 16;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_small_shape)
{
    size_t inputXSize = 64 * 128 * sizeof(half);
    size_t outputYSize = 64 * 128 * sizeof(int8_t);
    size_t mxScale1Size = 64 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 0.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 64;
    tilingData->colNum = 128;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 2;
    tilingData->colBlockLoopNum = 4;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 2;
    tilingData->normalCoreColTileNum = 4;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 1;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_large_shape)
{
    size_t inputXSize = 512 * 1024 * sizeof(half);
    size_t outputYSize = 512 * 1024 * sizeof(int8_t);
    size_t mxScale1Size = 512 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 1024 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 8;
    tilingData->usedCoreNum = 8;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 0.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 512;
    tilingData->colNum = 1024;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 16;
    tilingData->colBlockLoopNum = 32;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 2;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 32;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 2;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_batch_size)
{
    size_t inputXSize = 2 * 256 * 256 * sizeof(half);
    size_t outputYSize = 2 * 256 * 256 * sizeof(int8_t);
    size_t mxScale1Size = 2 * 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 0.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 2;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 8;
    tilingData->colBlockLoopNum = 8;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_non_aligned_cols)
{
    size_t inputXSize = 128 * 200 * sizeof(half);
    size_t outputYSize = 128 * 200 * sizeof(int8_t);
    size_t mxScale1Size = 128 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 200 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 2;
    tilingData->usedCoreNum = 2;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 40;
    tilingData->dstTypeMax = 0.0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 128;
    tilingData->colNum = 200;
    tilingData->singleBatchRowBlockLoopNum = 1;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 8;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 2;
    tilingData->rowUbFactor = 1;
    tilingData->colUbFactor = 1;
    tilingData->rowTileNum = 2;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 4;
    tilingData->normalCoreColTileNum = 8;
    tilingData->tailCoreRowTileNum = 0;
    tilingData->tailCoreColTileNum = 0;
    tilingData->rowNormalCoreNum = 2;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4,2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

