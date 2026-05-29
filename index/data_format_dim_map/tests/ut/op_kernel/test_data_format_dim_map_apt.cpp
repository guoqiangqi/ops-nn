/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/data_format_dim_map_apt.cpp"

using namespace std;

class DataFormatDimMapKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "DataFormatDimMapKernelTest SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "DataFormatDimMapKernelTest TearDown\n" << endl; }
};

// Helper: fill TilingData for NHWC→NCHW (formatLen=4, table=[0,2,3,1,...])
static void FillTilingNh2Nc(int64_t totalNum, DataFormatDimMapTilingData* td,
                             int64_t blockFactor = 64, int64_t ubFactor = 32) {
    memset(td, 0, sizeof(DataFormatDimMapTilingData));
    td->totalNum = totalNum;
    td->blockFactor = blockFactor;
    td->ubFactor = ubFactor;
    td->formatLen = 4;
    td->expandedTable[0] = 0; td->expandedTable[1] = 2;
    td->expandedTable[2] = 3; td->expandedTable[3] = 1;
    td->expandedTable[4] = 0; td->expandedTable[5] = 2;
    td->expandedTable[6] = 3; td->expandedTable[7] = 1;
}

TEST_F(DataFormatDimMapKernelTest, nhwc_to_nchw_int32_4elem)
{
    int64_t totalNum = 4;
    size_t elemSize = sizeof(int32_t);
    size_t inputByteSize = totalNum * elemSize;
    size_t outputByteSize = totalNum * elemSize;
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(DataFormatDimMapTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    // x = [0, 1, 2, 3] (NHWC dim indices)
    int32_t inputData[4] = {0, 1, 2, 3};
    memcpy(x, inputData, inputByteSize);

    auto* td = reinterpret_cast<DataFormatDimMapTilingData*>(tiling);
    FillTilingNh2Nc(totalNum, td);

    uint64_t tilingKey = 0;  // D_T_X=int32_t encoded
    uint32_t blockDim = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::data_format_dim_map<int32_t>(x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x, y, workspace, tiling);

    int32_t output[4];
    memcpy(output, y, outputByteSize);
    ASSERT_EQ(output[0], 0) << "NHWC N→NCHW N: should be 0";
    ASSERT_EQ(output[1], 2) << "NHWC H→NCHW H: should be 2";
    ASSERT_EQ(output[2], 3) << "NHWC W→NCHW W: should be 3";
    ASSERT_EQ(output[3], 1) << "NHWC C→NCHW C: should be 1";

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(DataFormatDimMapKernelTest, nhwc_to_nchw_int64_4elem)
{
    int64_t totalNum = 4;
    size_t elemSize = sizeof(int64_t);
    size_t inputByteSize = totalNum * elemSize;
    size_t outputByteSize = totalNum * elemSize;
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(DataFormatDimMapTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    int64_t inputData[4] = {0, 1, 2, 3};
    memcpy(x, inputData, inputByteSize);

    auto* td = reinterpret_cast<DataFormatDimMapTilingData*>(tiling);
    FillTilingNh2Nc(totalNum, td);

    uint64_t tilingKey = 1;  // D_T_X=int64_t encoded
    uint32_t blockDim = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::data_format_dim_map<int64_t>(x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x, y, workspace, tiling);

    int64_t output[4];
    memcpy(output, y, outputByteSize);
    ASSERT_EQ(output[0], 0);
    ASSERT_EQ(output[1], 2);
    ASSERT_EQ(output[2], 3);
    ASSERT_EQ(output[3], 1);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(DataFormatDimMapKernelTest, nhwc_to_nchw_int32_negative_indices)
{
    int64_t totalNum = 4;
    size_t inputByteSize = totalNum * sizeof(int32_t);
    size_t outputByteSize = totalNum * sizeof(int32_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(DataFormatDimMapTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    // x = [-1, -2, -3, -4] → wrap to [3, 2, 1, 0] → map: [1, 3, 2, 0]
    int32_t inputData[4] = {-1, -2, -3, -4};
    memcpy(x, inputData, inputByteSize);

    auto* td = reinterpret_cast<DataFormatDimMapTilingData*>(tiling);
    FillTilingNh2Nc(totalNum, td);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::data_format_dim_map<int32_t>(x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x, y, workspace, tiling);

    int32_t output[4];
    memcpy(output, y, outputByteSize);
    ASSERT_EQ(output[0], 1) << "-1 → 3 → dst 1";
    ASSERT_EQ(output[1], 3) << "-2 → 2 → dst 3";
    ASSERT_EQ(output[2], 2) << "-3 → 1 → dst 2";
    ASSERT_EQ(output[3], 0) << "-4 → 0 → dst 0";

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(DataFormatDimMapKernelTest, nhwc_to_nchw_int32_large_data)
{
    int64_t totalNum = 2048;
    size_t inputByteSize = totalNum * sizeof(int32_t);
    size_t outputByteSize = totalNum * sizeof(int32_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(DataFormatDimMapTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    // All indices = 0 (N stays N) — 2048 elements
    memset(x, 0, inputByteSize);
    memset(y, 0xFF, outputByteSize);

    auto* td = reinterpret_cast<DataFormatDimMapTilingData*>(tiling);
    FillTilingNh2Nc(totalNum, td, /*blockFactor=*/256, /*ubFactor=*/64);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 2;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::data_format_dim_map<int32_t>(x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x, y, workspace, tiling);

    // All outputs should be 0 (N→0)
    int32_t* output = reinterpret_cast<int32_t*>(y);
    for (int64_t i = 0; i < totalNum; i++) {
        ASSERT_EQ(output[i], 0) << "mismatch at index " << i;
    }

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}
