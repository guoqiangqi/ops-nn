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
 * \file test_masked_scatter_with_position.cpp
 * \brief kernel UT for masked_scatter_with_position
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/masked_scatter_with_position.cpp"
#include "../../../op_kernel/masked_scatter_with_position_tiling_struct.h"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void masked_scatter_with_position(
    GM_ADDR x, GM_ADDR mask, GM_ADDR position, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

// Tiling key constants (must match masked_scatter_with_position.cpp)
#define BA_INT32_TILING_KEY 100
#define BA_INT64_TILING_KEY 101
#define AB_INT32_TILING_KEY 200
#define AB_INT64_TILING_KEY 201

class masked_scatter_with_position_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "masked_scatter_with_position_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "masked_scatter_with_position_test TearDown\n" << endl; }
};

// Tiling key 100: BA pattern, INT32 compute type
// x shape [4, 32] = 128 elements, mask broadcast along inner dim (shape [32])
TEST_F(masked_scatter_with_position_test, test_ba_int32)
{
    int64_t xOuter = 4;
    int64_t xInner = 32;
    int64_t xNum = xOuter * xInner; // 128

    size_t xByteSize = xNum * sizeof(float);
    size_t maskByteSize = xInner * sizeof(bool);
    size_t positionByteSize = xInner * sizeof(int64_t);
    size_t updatesByteSize = xNum * sizeof(float);
    size_t yByteSize = xNum * sizeof(float);
    size_t tilingSize = sizeof(MaskedScatterWithPositionTilingData);
    size_t workSpaceSize = 8 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(maskByteSize);
    uint8_t* position = (uint8_t*)AscendC::GmAlloc(positionByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    MaskedScatterWithPositionTilingData tilingData = {};
    tilingData.xNum = xNum;
    tilingData.xInner = xInner;
    tilingData.updatesEleNums = xNum;
    tilingData.pattern = 0; // BA
    tilingData.computeType = 0; // INT32
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BA_INT32_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_scatter_with_position, numBlocks, x, mask, position, updates, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mask);
    AscendC::GmFree(position);
    AscendC::GmFree(updates);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Tiling key 101: BA pattern, INT64 compute type
// x shape [4, 32] = 128 elements, mask broadcast along inner dim (shape [32])
TEST_F(masked_scatter_with_position_test, test_ba_int64)
{
    int64_t xOuter = 4;
    int64_t xInner = 32;
    int64_t xNum = xOuter * xInner; // 128

    size_t xByteSize = xNum * sizeof(float);
    size_t maskByteSize = xInner * sizeof(bool);
    size_t positionByteSize = xInner * sizeof(int64_t);
    size_t updatesByteSize = xNum * sizeof(float);
    size_t yByteSize = xNum * sizeof(float);
    size_t tilingSize = sizeof(MaskedScatterWithPositionTilingData);
    size_t workSpaceSize = 8 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(maskByteSize);
    uint8_t* position = (uint8_t*)AscendC::GmAlloc(positionByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    MaskedScatterWithPositionTilingData tilingData = {};
    tilingData.xNum = xNum;
    tilingData.xInner = xInner;
    tilingData.updatesEleNums = xNum;
    tilingData.pattern = 0; // BA
    tilingData.computeType = 1; // INT64
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BA_INT64_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_scatter_with_position, numBlocks, x, mask, position, updates, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mask);
    AscendC::GmFree(position);
    AscendC::GmFree(updates);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Tiling key 200: AB pattern, INT32 compute type
// x shape [4, 32] = 128 elements, mask broadcast along outer dim (shape [4])
TEST_F(masked_scatter_with_position_test, test_ab_int32)
{
    int64_t xOuter = 4;
    int64_t xInner = 32;
    int64_t xNum = xOuter * xInner; // 128

    size_t xByteSize = xNum * sizeof(float);
    size_t maskByteSize = xOuter * sizeof(bool);
    size_t positionByteSize = xOuter * sizeof(int64_t);
    size_t updatesByteSize = xNum * sizeof(float);
    size_t yByteSize = xNum * sizeof(float);
    size_t tilingSize = sizeof(MaskedScatterWithPositionTilingData);
    size_t workSpaceSize = 8 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(maskByteSize);
    uint8_t* position = (uint8_t*)AscendC::GmAlloc(positionByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    MaskedScatterWithPositionTilingData tilingData = {};
    tilingData.xNum = xNum;
    tilingData.xInner = xInner;
    tilingData.updatesEleNums = xNum;
    tilingData.pattern = 1; // AB
    tilingData.computeType = 0; // INT32
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(AB_INT32_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_scatter_with_position, numBlocks, x, mask, position, updates, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mask);
    AscendC::GmFree(position);
    AscendC::GmFree(updates);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Tiling key 201: AB pattern, INT64 compute type
// x shape [4, 32] = 128 elements, mask broadcast along outer dim (shape [4])
TEST_F(masked_scatter_with_position_test, test_ab_int64)
{
    int64_t xOuter = 4;
    int64_t xInner = 32;
    int64_t xNum = xOuter * xInner; // 128

    size_t xByteSize = xNum * sizeof(float);
    size_t maskByteSize = xOuter * sizeof(bool);
    size_t positionByteSize = xOuter * sizeof(int64_t);
    size_t updatesByteSize = xNum * sizeof(float);
    size_t yByteSize = xNum * sizeof(float);
    size_t tilingSize = sizeof(MaskedScatterWithPositionTilingData);
    size_t workSpaceSize = 8 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(maskByteSize);
    uint8_t* position = (uint8_t*)AscendC::GmAlloc(positionByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    MaskedScatterWithPositionTilingData tilingData = {};
    tilingData.xNum = xNum;
    tilingData.xInner = xInner;
    tilingData.updatesEleNums = xNum;
    tilingData.pattern = 1; // AB
    tilingData.computeType = 1; // INT64
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(AB_INT64_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_scatter_with_position, numBlocks, x, mask, position, updates, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mask);
    AscendC::GmFree(position);
    AscendC::GmFree(updates);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}