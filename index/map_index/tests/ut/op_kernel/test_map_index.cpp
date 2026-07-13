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
 * \file test_map_index.cpp
 * \brief kernel UT for map_index
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "map_index_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void map_index(
    GM_ADDR x, GM_ADDR data_seq, GM_ADDR level_index, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class map_index_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "map_index_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "map_index_test TearDown\n" << endl; }
};

// Basic case: x dim=64, data_seq dim=640 (10 rows), matching row at index 3
TEST_F(map_index_test, test_basic_match_row3)
{
    int64_t xDim = 64;
    int64_t dataSeqDim = 640;
    int64_t dim0Size = dataSeqDim / xDim; // 10 rows
    int64_t levelIndexDim = dim0Size;
    int64_t yDim = 1;

    size_t xSize = xDim * sizeof(int32_t);
    size_t dataSeqSize = dataSeqDim * sizeof(int32_t);
    size_t levelIndexSize = levelIndexDim * sizeof(int32_t);
    size_t ySize = yDim * sizeof(int32_t);
    size_t tilingSize = sizeof(MapIndexTilingData);
    size_t workSpaceSize = 20 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dataSeq = (uint8_t*)AscendC::GmAlloc(dataSeqSize);
    uint8_t* levelIndex = (uint8_t*)AscendC::GmAlloc(levelIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    // Initialize x with values 1..64
    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)x)[i] = static_cast<int32_t>(i + 1);
    }

    // Initialize data_seq: fill all with 0, then set row 3 to match x
    memset(dataSeq, 0, dataSeqSize);
    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)dataSeq)[3 * xDim + i] = static_cast<int32_t>(i + 1);
    }

    // Initialize level_index with 0 (dummy)
    memset(levelIndex, 0, levelIndexSize);

    int64_t dim1SizeAlign = ((xDim + 63) / 64) * 64; // align to 64

    MapIndexTilingData tilingData = {};
    tilingData.totalCoreNum = 64;
    tilingData.usedCoreNum = 1;
    tilingData.normalCoreProcessNum = dim0Size;
    tilingData.tailCoreProcessNum = dim0Size;
    tilingData.Dim1Size = xDim;
    tilingData.Dim1SizeAlign = dim1SizeAlign;
    tilingData.CopyInDim0 = dim0Size;
    tilingData.CopyInDim0Times = 1;
    tilingData.tailCopyInDim0Times = 1;
    tilingData.doubleBuffNum = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(map_index, 1, x, dataSeq, levelIndex, y, workspace, tiling);

    int32_t result = ((int32_t*)y)[0];
    EXPECT_EQ(result, 3);

    AscendC::GmFree(x);
    AscendC::GmFree(dataSeq);
    AscendC::GmFree(levelIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// First row match: matching row at index 0
TEST_F(map_index_test, test_match_row0)
{
    int64_t xDim = 64;
    int64_t dataSeqDim = 640;
    int64_t dim0Size = dataSeqDim / xDim;
    int64_t levelIndexDim = dim0Size;
    int64_t yDim = 1;

    size_t xSize = xDim * sizeof(int32_t);
    size_t dataSeqSize = dataSeqDim * sizeof(int32_t);
    size_t levelIndexSize = levelIndexDim * sizeof(int32_t);
    size_t ySize = yDim * sizeof(int32_t);
    size_t tilingSize = sizeof(MapIndexTilingData);
    size_t workSpaceSize = 20 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dataSeq = (uint8_t*)AscendC::GmAlloc(dataSeqSize);
    uint8_t* levelIndex = (uint8_t*)AscendC::GmAlloc(levelIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)x)[i] = static_cast<int32_t>(i + 1);
    }

    memset(dataSeq, 0, dataSeqSize);
    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)dataSeq)[i] = static_cast<int32_t>(i + 1);
    }

    memset(levelIndex, 0, levelIndexSize);

    int64_t dim1SizeAlign = ((xDim + 63) / 64) * 64;

    MapIndexTilingData tilingData = {};
    tilingData.totalCoreNum = 64;
    tilingData.usedCoreNum = 1;
    tilingData.normalCoreProcessNum = dim0Size;
    tilingData.tailCoreProcessNum = dim0Size;
    tilingData.Dim1Size = xDim;
    tilingData.Dim1SizeAlign = dim1SizeAlign;
    tilingData.CopyInDim0 = dim0Size;
    tilingData.CopyInDim0Times = 1;
    tilingData.tailCopyInDim0Times = 1;
    tilingData.doubleBuffNum = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(map_index, 1, x, dataSeq, levelIndex, y, workspace, tiling);

    int32_t result = ((int32_t*)y)[0];
    EXPECT_EQ(result, 0);

    AscendC::GmFree(x);
    AscendC::GmFree(dataSeq);
    AscendC::GmFree(levelIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// No match: all data_seq rows are filled with 0, x is filled with 1..64
TEST_F(map_index_test, test_no_match)
{
    int64_t xDim = 64;
    int64_t dataSeqDim = 640;
    int64_t dim0Size = dataSeqDim / xDim;
    int64_t levelIndexDim = dim0Size;
    int64_t yDim = 1;

    size_t xSize = xDim * sizeof(int32_t);
    size_t dataSeqSize = dataSeqDim * sizeof(int32_t);
    size_t levelIndexSize = levelIndexDim * sizeof(int32_t);
    size_t ySize = yDim * sizeof(int32_t);
    size_t tilingSize = sizeof(MapIndexTilingData);
    size_t workSpaceSize = 20 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dataSeq = (uint8_t*)AscendC::GmAlloc(dataSeqSize);
    uint8_t* levelIndex = (uint8_t*)AscendC::GmAlloc(levelIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)x)[i] = static_cast<int32_t>(i + 1);
    }

    // All data_seq rows are 0, so no match
    memset(dataSeq, 0, dataSeqSize);
    memset(levelIndex, 0, levelIndexSize);

    int64_t dim1SizeAlign = ((xDim + 63) / 64) * 64;

    MapIndexTilingData tilingData = {};
    tilingData.totalCoreNum = 64;
    tilingData.usedCoreNum = 1;
    tilingData.normalCoreProcessNum = dim0Size;
    tilingData.tailCoreProcessNum = dim0Size;
    tilingData.Dim1Size = xDim;
    tilingData.Dim1SizeAlign = dim1SizeAlign;
    tilingData.CopyInDim0 = dim0Size;
    tilingData.CopyInDim0Times = 1;
    tilingData.tailCopyInDim0Times = 1;
    tilingData.doubleBuffNum = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(map_index, 1, x, dataSeq, levelIndex, y, workspace, tiling);

    int32_t result = ((int32_t*)y)[0];
    EXPECT_EQ(result, -1);

    AscendC::GmFree(x);
    AscendC::GmFree(dataSeq);
    AscendC::GmFree(levelIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Larger x: x dim=128, data_seq dim=2560 (20 rows), matching row at index 5
TEST_F(map_index_test, test_large_x_dim)
{
    int64_t xDim = 128;
    int64_t dataSeqDim = 2560;
    int64_t dim0Size = dataSeqDim / xDim; // 20 rows
    int64_t levelIndexDim = dim0Size;
    int64_t yDim = 1;

    size_t xSize = xDim * sizeof(int32_t);
    size_t dataSeqSize = dataSeqDim * sizeof(int32_t);
    size_t levelIndexSize = levelIndexDim * sizeof(int32_t);
    size_t ySize = yDim * sizeof(int32_t);
    size_t tilingSize = sizeof(MapIndexTilingData);
    size_t workSpaceSize = 20 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dataSeq = (uint8_t*)AscendC::GmAlloc(dataSeqSize);
    uint8_t* levelIndex = (uint8_t*)AscendC::GmAlloc(levelIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)x)[i] = static_cast<int32_t>(i + 1);
    }

    memset(dataSeq, 0, dataSeqSize);
    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)dataSeq)[5 * xDim + i] = static_cast<int32_t>(i + 1);
    }

    memset(levelIndex, 0, levelIndexSize);

    int64_t dim1SizeAlign = ((xDim + 63) / 64) * 64; // 128 is already aligned to 64 -> 128

    MapIndexTilingData tilingData = {};
    tilingData.totalCoreNum = 64;
    tilingData.usedCoreNum = 1;
    tilingData.normalCoreProcessNum = dim0Size;
    tilingData.tailCoreProcessNum = dim0Size;
    tilingData.Dim1Size = xDim;
    tilingData.Dim1SizeAlign = dim1SizeAlign;
    tilingData.CopyInDim0 = dim0Size;
    tilingData.CopyInDim0Times = 1;
    tilingData.tailCopyInDim0Times = 1;
    tilingData.doubleBuffNum = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(map_index, 1, x, dataSeq, levelIndex, y, workspace, tiling);

    int32_t result = ((int32_t*)y)[0];
    EXPECT_EQ(result, 5);

    AscendC::GmFree(x);
    AscendC::GmFree(dataSeq);
    AscendC::GmFree(levelIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// x dim aligned to 64: x dim=50, data_seq dim=500 (10 rows), matching row at index 7
TEST_F(map_index_test, test_unaligned_x_dim)
{
    int64_t xDim = 50;
    int64_t dataSeqDim = 500;
    int64_t dim0Size = dataSeqDim / xDim; // 10 rows
    int64_t levelIndexDim = dim0Size;
    int64_t yDim = 1;

    size_t xSize = xDim * sizeof(int32_t);
    size_t dataSeqSize = dataSeqDim * sizeof(int32_t);
    size_t levelIndexSize = levelIndexDim * sizeof(int32_t);
    size_t ySize = yDim * sizeof(int32_t);
    size_t tilingSize = sizeof(MapIndexTilingData);
    size_t workSpaceSize = 20 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dataSeq = (uint8_t*)AscendC::GmAlloc(dataSeqSize);
    uint8_t* levelIndex = (uint8_t*)AscendC::GmAlloc(levelIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)x)[i] = static_cast<int32_t>(i + 1);
    }

    memset(dataSeq, 0, dataSeqSize);
    for (int64_t i = 0; i < xDim; i++) {
        ((int32_t*)dataSeq)[7 * xDim + i] = static_cast<int32_t>(i + 1);
    }

    memset(levelIndex, 0, levelIndexSize);

    int64_t dim1SizeAlign = ((xDim + 63) / 64) * 64; // align 50 to 64

    MapIndexTilingData tilingData = {};
    tilingData.totalCoreNum = 64;
    tilingData.usedCoreNum = 1;
    tilingData.normalCoreProcessNum = dim0Size;
    tilingData.tailCoreProcessNum = dim0Size;
    tilingData.Dim1Size = xDim;
    tilingData.Dim1SizeAlign = dim1SizeAlign;
    tilingData.CopyInDim0 = dim0Size;
    tilingData.CopyInDim0Times = 1;
    tilingData.tailCopyInDim0Times = 1;
    tilingData.doubleBuffNum = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(map_index, 1, x, dataSeq, levelIndex, y, workspace, tiling);

    int32_t result = ((int32_t*)y)[0];
    EXPECT_EQ(result, 7);

    AscendC::GmFree(x);
    AscendC::GmFree(dataSeq);
    AscendC::GmFree(levelIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}