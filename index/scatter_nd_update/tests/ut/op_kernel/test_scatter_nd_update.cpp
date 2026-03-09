/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "scatter_nd_update_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void scatter_nd_update(
    GM_ADDR varRef, GM_ADDR indices, GM_ADDR updates, GM_ADDR output, GM_ADDR workSpace, GM_ADDR tiling);

class ScatterNdUpdateTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ScatterNdUpdateTest SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "ScatterNdUpdateTest TearDown\n" << endl;
    }
};

/**
 * @brief tilingKey=10: int32 + 非排序
 */
TEST_F(ScatterNdUpdateTest, test_tiling_key_10)
{
    // var_shape = [100, 100], indices_shape = [20, 2], updates_shape = [20]
    size_t var_size = 100 * 100 * sizeof(float);
    size_t indices_size = 20 * 2 * sizeof(int32_t);
    size_t updates_size = 20 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 20;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 1;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 32;
    tilingData->linearIndexTiling.indicesMask[0] = 100;
    tilingData->linearIndexTiling.indicesMask[1] = 1;
    tilingData->linearIndexTiling.isInt64Indices = 0;
    tilingData->linearIndexTiling.needLargeIndexKernel = 0;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 1;
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 1;
    tilingData->scatterTiling.scatterTileTail = 1;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(10);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief tilingKey=11: int32 + 排序
 */
TEST_F(ScatterNdUpdateTest, test_tiling_key_11)
{
    // var_shape = [100, 100], indices_shape = [50, 2], updates_shape = [50]
    size_t var_size = 100 * 100 * sizeof(float);
    size_t indices_size = 50 * 2 * sizeof(int32_t);
    size_t updates_size = 50 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 50;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 1;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 56;
    tilingData->linearIndexTiling.indicesMask[0] = 100;
    tilingData->linearIndexTiling.indicesMask[1] = 1;
    tilingData->linearIndexTiling.isInt64Indices = 0;
    tilingData->linearIndexTiling.needLargeIndexKernel = 0;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 1;
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 1;
    tilingData->scatterTiling.scatterTileTail = 1;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(11);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief tilingKey=20: int64 cast + 非排序
 */
TEST_F(ScatterNdUpdateTest, test_tiling_key_20)
{
    // var_shape = [100, 100], indices_shape = [20, 2], updates_shape = [20]
    // int64 indices
    size_t var_size = 100 * 100 * sizeof(float);
    size_t indices_size = 20 * 2 * sizeof(int64_t);
    size_t updates_size = 20 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 20;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 1;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 32;
    tilingData->linearIndexTiling.indicesMask[0] = 100;
    tilingData->linearIndexTiling.indicesMask[1] = 1;
    tilingData->linearIndexTiling.isInt64Indices = 1;
    tilingData->linearIndexTiling.needLargeIndexKernel = 0;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 1;
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 1;
    tilingData->scatterTiling.scatterTileTail = 1;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(20);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief tilingKey=21: int64 cast + 排序
 */
TEST_F(ScatterNdUpdateTest, test_tiling_key_21)
{
    // var_shape = [100, 100], indices_shape = [50, 2], updates_shape = [50]
    // int64 indices
    size_t var_size = 100 * 100 * sizeof(float);
    size_t indices_size = 50 * 2 * sizeof(int64_t);
    size_t updates_size = 50 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 50;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 1;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 56;
    tilingData->linearIndexTiling.indicesMask[0] = 100;
    tilingData->linearIndexTiling.indicesMask[1] = 1;
    tilingData->linearIndexTiling.isInt64Indices = 1;
    tilingData->linearIndexTiling.needLargeIndexKernel = 0;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 1;
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 1;
    tilingData->scatterTiling.scatterTileTail = 1;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(21);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief tilingKey=30: int64 大索引场景
 */
TEST_F(ScatterNdUpdateTest, test_tiling_key_30)
{
    // 大索引场景测试
    size_t var_size = 100 * 100 * sizeof(float);
    size_t indices_size = 10 * 2 * sizeof(int64_t);
    size_t updates_size = 10 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LargeIndex 场景不需要 LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 0;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 0;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 0;
    tilingData->linearIndexTiling.indicesMask[0] = 100;
    tilingData->linearIndexTiling.indicesMask[1] = 1;
    tilingData->linearIndexTiling.isInt64Indices = 1;
    tilingData->linearIndexTiling.needLargeIndexKernel = 1;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 1;
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 1;
    tilingData->scatterTiling.scatterTileTail = 1;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(30);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief 带尾轴的测试
 */
TEST_F(ScatterNdUpdateTest, test_with_trailing_dim)
{
    // var_shape = [100, 100, 4], indices_shape = [50, 2], updates_shape = [50, 4]
    size_t var_size = 100 * 100 * 4 * sizeof(float);
    size_t indices_size = 50 * 2 * sizeof(int32_t);
    size_t updates_size = 50 * 4 * sizeof(float);
    size_t output_size = var_size;
    size_t tiling_size = sizeof(ScatterNdUpdateTilingData);
    size_t workspace_size = 16 * 1024 * 1024;

    uint8_t* varRef = (uint8_t*)AscendC::GmAlloc(var_size);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indices_size);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updates_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);

    memset(workspace, 0, workspace_size);

    ScatterNdUpdateTilingData* tilingData = reinterpret_cast<ScatterNdUpdateTilingData*>(tiling);

    // LinearIndex Tiling
    tilingData->linearIndexTiling.coreNum = 1;
    tilingData->linearIndexTiling.ubSize = 196608;
    tilingData->linearIndexTiling.indexDim = 2;
    tilingData->linearIndexTiling.blockLength = 4096;
    tilingData->linearIndexTiling.blockNum = 0;
    tilingData->linearIndexTiling.blockRemainLength = 50;
    tilingData->linearIndexTiling.tailBlockNum = 0;
    tilingData->linearIndexTiling.frontBlockNum = 0;
    tilingData->linearIndexTiling.frontCoreNum = 1;
    tilingData->linearIndexTiling.tailCoreNum = 0;
    tilingData->linearIndexTiling.sortWorkspace = 56;
    tilingData->linearIndexTiling.indicesMask[0] = 400;  // 100 * 4
    tilingData->linearIndexTiling.indicesMask[1] = 4;
    tilingData->linearIndexTiling.isInt64Indices = 0;
    tilingData->linearIndexTiling.needLargeIndexKernel = 0;

    // Scatter Tiling
    tilingData->scatterTiling.scatterLength = 4;  // 尾轴长度
    tilingData->scatterTiling.tailRow = 10000;
    tilingData->scatterTiling.frontRow = 10001;
    tilingData->scatterTiling.frontNum = 0;
    tilingData->scatterTiling.tailNum = 0;
    tilingData->scatterTiling.ubLengthForUpdates = 45056;
    tilingData->scatterTiling.scatterAlignLength = 8;
    tilingData->scatterTiling.formDim = 0;
    tilingData->scatterTiling.copyRow = 5632;
    tilingData->scatterTiling.scatterTileNum = 1;
    tilingData->scatterTiling.scatterTileLength = 4;
    tilingData->scatterTiling.scatterTileTail = 4;
    tilingData->scatterTiling.scatterTileAlignLength = 8;

    ICPU_SET_TILING_KEY(11);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, 1, varRef, indices, updates, output, workspace, tiling);

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    AscendC::GmFree(varRef);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
