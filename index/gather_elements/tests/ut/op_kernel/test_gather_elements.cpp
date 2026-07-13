/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
#include "gather_elements_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void gather_elements(
    GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class gather_elements_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gather_elements_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "gather_elements_test TearDown\n" << endl; }
};

// Contiguous 2D, INT32, axis=0, FP32 → tilingKey = 200
TEST_F(gather_elements_test, test_contiguous_dim2_int32_axis0_fp32)
{
    int64_t xShape[2] = {4, 3};
    int64_t indexShape[2] = {2, 2};
    int64_t axis = 0;

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t indexSize = indexShape[0] * indexShape[1] * sizeof(int32_t);
    size_t ySize = indexShape[0] * indexShape[1] * sizeof(float);
    size_t tilingSize = sizeof(GatherElementsTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* index = (uint8_t*)AscendC::GmAlloc(indexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherElementsTilingData tilingData = {};
    tilingData.axis = axis;
    tilingData.usedCore = 1;
    tilingData.perCoreNum = indexShape[0] * indexShape[1];
    tilingData.tailCoreNum = 0;
    tilingData.xAfterAxis = xShape[1];
    tilingData.idxAfterAxis = indexShape[1];
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.indexShape[0] = indexShape[0];
    tilingData.indexShape[1] = indexShape[1];
    tilingData.xStrideArr[0] = xShape[1];
    tilingData.xStrideArr[1] = 1;
    tilingData.indexStrideArr[0] = indexShape[1];
    tilingData.indexStrideArr[1] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(200);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_elements, 1, x, index, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(index);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Contiguous 3D, INT32, axis=2, FP16 → tilingKey = 302
TEST_F(gather_elements_test, test_contiguous_dim3_int32_axis2_fp16)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indexShape[3] = {2, 3, 2};
    int64_t axis = 2;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indexSize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(int32_t);
    size_t ySize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherElementsTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* index = (uint8_t*)AscendC::GmAlloc(indexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherElementsTilingData tilingData = {};
    tilingData.axis = axis;
    tilingData.usedCore = 1;
    tilingData.perCoreNum = indexShape[0] * indexShape[1] * indexShape[2];
    tilingData.tailCoreNum = 0;
    tilingData.xAfterAxis = 1;
    tilingData.idxAfterAxis = 1;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indexShape[0] = indexShape[0];
    tilingData.indexShape[1] = indexShape[1];
    tilingData.indexShape[2] = indexShape[2];
    tilingData.xStrideArr[0] = xShape[1] * xShape[2];
    tilingData.xStrideArr[1] = xShape[2];
    tilingData.xStrideArr[2] = 1;
    tilingData.indexStrideArr[0] = indexShape[1] * indexShape[2];
    tilingData.indexStrideArr[1] = indexShape[2];
    tilingData.indexStrideArr[2] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(302);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_elements, 1, x, index, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(index);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Contiguous 2D, INT64, axis=1, FP32 → tilingKey = 211
TEST_F(gather_elements_test, test_contiguous_dim2_int64_axis1_fp32)
{
    int64_t xShape[2] = {4, 3};
    int64_t indexShape[2] = {4, 2};
    int64_t axis = 1;

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t indexSize = indexShape[0] * indexShape[1] * sizeof(int64_t);
    size_t ySize = indexShape[0] * indexShape[1] * sizeof(float);
    size_t tilingSize = sizeof(GatherElementsTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* index = (uint8_t*)AscendC::GmAlloc(indexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherElementsTilingData tilingData = {};
    tilingData.axis = axis;
    tilingData.usedCore = 1;
    tilingData.perCoreNum = indexShape[0] * indexShape[1];
    tilingData.tailCoreNum = 0;
    tilingData.xAfterAxis = 1;
    tilingData.idxAfterAxis = 1;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.indexShape[0] = indexShape[0];
    tilingData.indexShape[1] = indexShape[1];
    tilingData.xStrideArr[0] = xShape[1];
    tilingData.xStrideArr[1] = 1;
    tilingData.indexStrideArr[0] = indexShape[1];
    tilingData.indexStrideArr[1] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(211);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_elements, 1, x, index, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(index);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Non-contiguous 3D, INT32, axis=2, FP32 → tilingKey = 20302
TEST_F(gather_elements_test, test_no_contiguous_dim3_int32_axis2_fp32)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indexShape[3] = {2, 3, 2};
    int64_t axis = 2;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(float);
    size_t indexSize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(int32_t);
    size_t ySize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(float);
    size_t tilingSize = sizeof(GatherElementsNoContiguousTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* index = (uint8_t*)AscendC::GmAlloc(indexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherElementsNoContiguousTilingData tilingData = {};
    tilingData.axis = axis;
    tilingData.usedCore = 1;
    tilingData.perCoreNum = indexShape[0] * indexShape[1] * indexShape[2];
    tilingData.tailCoreNum = 0;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indexShape[0] = indexShape[0];
    tilingData.indexShape[1] = indexShape[1];
    tilingData.indexShape[2] = indexShape[2];
    tilingData.xStride[0] = xShape[1] * xShape[2];
    tilingData.xStride[1] = xShape[2];
    tilingData.xStride[2] = 1;
    tilingData.indexStride[0] = indexShape[1] * indexShape[2];
    tilingData.indexStride[1] = indexShape[2];
    tilingData.indexStride[2] = 1;
    tilingData.yStride[0] = indexShape[1] * indexShape[2];
    tilingData.yStride[1] = indexShape[2];
    tilingData.yStride[2] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(20302);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_elements, 1, x, index, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(index);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Non-contiguous 3D, INT64, axis=2, BF16 → tilingKey = 20312
TEST_F(gather_elements_test, test_no_contiguous_dim3_int64_axis2_bf16)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indexShape[3] = {2, 3, 2};
    int64_t axis = 2;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indexSize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(int64_t);
    size_t ySize = indexShape[0] * indexShape[1] * indexShape[2] * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherElementsNoContiguousTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* index = (uint8_t*)AscendC::GmAlloc(indexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherElementsNoContiguousTilingData tilingData = {};
    tilingData.axis = axis;
    tilingData.usedCore = 1;
    tilingData.perCoreNum = indexShape[0] * indexShape[1] * indexShape[2];
    tilingData.tailCoreNum = 0;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indexShape[0] = indexShape[0];
    tilingData.indexShape[1] = indexShape[1];
    tilingData.indexShape[2] = indexShape[2];
    tilingData.xStride[0] = xShape[1] * xShape[2];
    tilingData.xStride[1] = xShape[2];
    tilingData.xStride[2] = 1;
    tilingData.indexStride[0] = indexShape[1] * indexShape[2];
    tilingData.indexStride[1] = indexShape[2];
    tilingData.indexStride[2] = 1;
    tilingData.yStride[0] = indexShape[1] * indexShape[2];
    tilingData.yStride[1] = indexShape[2];
    tilingData.yStride[2] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(20312);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_elements, 1, x, index, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(index);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}