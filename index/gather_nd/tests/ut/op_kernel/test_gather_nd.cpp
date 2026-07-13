/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_nd.cpp
 * \brief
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
#include "gather_nd_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void gather_nd(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class gather_nd_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gather_nd_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "gather_nd_test TearDown\n" << endl; }
};

// MIX_KERNEL_X_B16_INDICES_32_INDEX_32 = 240UL
// x: FP16 shape [4,3,5], indices: INT32 shape [2,2], index_type: INT32
TEST_F(gather_nd_test, test_mix_kernel_x_b16_indices_32_index_32)
{
    int64_t xShape[3] = {8, 4, 127};
    int64_t indicesShape[3] = {10000, 1700, 2};
    int64_t gatherSize = 127;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2] * sizeof(int32_t);
    size_t ySize = indicesShape[0] * indicesShape[1] * gatherSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherNdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherNdTilingData tilingData = {};
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indicesShape[0] = indicesShape[0] * indicesShape[1];
    tilingData.indicesShape[1] = indicesShape[2];
    tilingData.rank = indicesShape[2];
    tilingData.gatherSize = gatherSize;
    tilingData.indicesNum = indicesShape[0] * indicesShape[1];
    tilingData.outputSize = tilingData.indicesNum * gatherSize;
    tilingData.blockFactor = tilingData.indicesNum / 40;
    tilingData.tailBlockFactor = tilingData.indicesNum - tilingData.blockFactor * 40;
    tilingData.blockNum = 40;
    tilingData.needCoreNum = 40;
    tilingData.dtypeSize = 2;
    tilingData.xUbSize = 65536;
    tilingData.indicesUbSize = 16384;
    tilingData.negativeIndexSupport = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(240);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_nd, 1, x, indices, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// MIX_KERNEL_X_B32_INDICES_32_INDEX_32 = 440UL
// x: FP32 shape [8,127,127], indices: INT32 shape [10000,1700,2], index_type: INT32
TEST_F(gather_nd_test, test_mix_kernel_x_b32_indices_32_index_32)
{
    int64_t xShape[3] = {8, 127, 127};
    int64_t indicesShape[3] = {10000, 1700, 2};
    int64_t gatherSize = 127;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(float);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2] * sizeof(int32_t);
    size_t ySize = indicesShape[0] * indicesShape[1] * gatherSize * sizeof(float);
    size_t tilingSize = sizeof(GatherNdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherNdTilingData tilingData = {};
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indicesShape[0] = indicesShape[0] * indicesShape[1];
    tilingData.indicesShape[1] = indicesShape[2];
    tilingData.rank = indicesShape[2];
    tilingData.gatherSize = gatherSize;
    tilingData.indicesNum = indicesShape[0] * indicesShape[1];
    tilingData.outputSize = tilingData.indicesNum * gatherSize;
    tilingData.blockFactor = tilingData.indicesNum / 40;
    tilingData.tailBlockFactor = tilingData.indicesNum - tilingData.blockFactor * 40;
    tilingData.blockNum = 40;
    tilingData.needCoreNum = 40;
    tilingData.dtypeSize = 4;
    tilingData.xUbSize = 65536;
    tilingData.indicesUbSize = 16384;
    tilingData.negativeIndexSupport = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(440);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_nd, 1, x, indices, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT_NOSUPPORT_NEGATIVE_X_B64_INDICES_64_INDEX_64 = 10000000001231101033UL
// x: INT64 shape [8,4,1], indices: INT64 shape [2,2], index_type: INT64
TEST_F(gather_nd_test, test_simt_nosupport_negative_x_b64_indices_64_index_64)
{
    int64_t xShape[3] = {8, 4, 1};
    int64_t indicesShape[2] = {2, 2};
    int64_t gatherSize = 1;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(int64_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int64_t);
    size_t ySize = indicesShape[0] * gatherSize * sizeof(int64_t);
    size_t tilingSize = sizeof(GatherNdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherNdTilingData tilingData = {};
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.indicesShape[0] = indicesShape[0];
    tilingData.indicesShape[1] = indicesShape[1];
    tilingData.rank = indicesShape[1];
    tilingData.gatherSize = gatherSize;
    tilingData.indicesNum = indicesShape[0];
    tilingData.outputSize = tilingData.indicesNum * gatherSize;
    tilingData.blockFactor = tilingData.indicesNum / 1;
    tilingData.tailBlockFactor = 0;
    tilingData.blockNum = 1;
    tilingData.needCoreNum = 1;
    tilingData.dtypeSize = 8;
    tilingData.xUbSize = 65536;
    tilingData.indicesUbSize = 16384;
    tilingData.negativeIndexSupport = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(10000000001231101033UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_nd, 1, x, indices, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_GA_ALL_LOAD_TILING_KEY = 3000UL
// x: FP16 shape [64,6,49], indices: INT32 shape [10,33,24,1], GaAllLoad path
TEST_F(gather_nd_test, test_simd_ga_all_load)
{
    int64_t xShape[3] = {64, 6, 49};
    int64_t indicesShape[4] = {10, 33, 24, 1};
    int64_t rank = 1;
    int64_t gSize = 49;
    int64_t aSize = 6;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2] * indicesShape[3] * sizeof(int32_t);
    size_t ySize = indicesShape[0] * indicesShape[1] * indicesShape[2] * aSize * gSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherNdGaAllLoadTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherNdGaAllLoadTilingData tilingData = {};
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.rank = rank;
    tilingData.gSize = gSize;
    tilingData.aSize = aSize;
    tilingData.aSizeAligned = ((aSize + 15) / 16) * 16;
    tilingData.indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2];
    tilingData.usedCoreNum = 1;
    tilingData.indicesOuter = indicesShape[0] * indicesShape[1] * indicesShape[2];
    tilingData.normalCoreIndicesNum = tilingData.indicesOuter;
    tilingData.tailCoreIndicesNum = 0;
    tilingData.xBufferSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    tilingData.indicesBufferSize = tilingData.indicesSize * sizeof(int32_t);
    tilingData.yBufferSize = tilingData.indicesSize * aSize * gSize * sizeof(uint16_t);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(3000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_nd, 1, x, indices, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_GA_FULL_LOAD_VGATHER_TILING_KEY = 4000UL
// x: FP16 shape [64,6,41], indices: INT32 shape [10,33,24,1], GaAllLoad vgather path
TEST_F(gather_nd_test, test_simd_ga_full_load_vgather)
{
    int64_t xShape[3] = {64, 6, 41};
    int64_t indicesShape[4] = {10, 33, 24, 1};
    int64_t rank = 1;
    int64_t gSize = 41;
    int64_t aSize = 6;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2] * indicesShape[3] * sizeof(int32_t);
    size_t ySize = indicesShape[0] * indicesShape[1] * indicesShape[2] * aSize * gSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherNdGaAllLoadTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    GatherNdGaAllLoadTilingData tilingData = {};
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.xShape[2] = xShape[2];
    tilingData.rank = rank;
    tilingData.gSize = gSize;
    tilingData.aSize = aSize;
    tilingData.aSizeAligned = ((aSize + 15) / 16) * 16;
    tilingData.indicesSize = indicesShape[0] * indicesShape[1] * indicesShape[2];
    tilingData.usedCoreNum = 1;
    tilingData.indicesOuter = indicesShape[0] * indicesShape[1] * indicesShape[2];
    tilingData.normalCoreIndicesNum = tilingData.indicesOuter;
    tilingData.tailCoreIndicesNum = 0;
    tilingData.xBufferSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    tilingData.indicesBufferSize = tilingData.indicesSize * sizeof(int32_t);
    tilingData.yBufferSize = tilingData.indicesSize * aSize * gSize * sizeof(uint16_t);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(4000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_nd, 1, x, indices, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}