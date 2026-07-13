/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <array>
#include <vector>
#include <iostream>
#include <string>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#endif

using namespace std;

struct ScatterSubTilingData {
    uint64_t varShape[2];
    uint64_t blockFactor;
    uint64_t tailBlockFactor;
    uint64_t ubFactor;
    uint64_t tailUbFactor;
    uint64_t tailCoreTailUbFactor;
    uint64_t indicesSize;
    uint64_t indicesUbFactor;
    uint64_t indicesLoopSize;
    uint64_t indicesTailUbFactor;
    uint64_t tailCoreIndicesLoopSize;
    uint64_t tailCoreIndicesTailUbFactor;
    uint64_t updatesUbFactor;
    uint64_t updatesLoopSize;
    uint64_t updatesTailUbFactor;
    uint64_t copyCoreNum;
    uint64_t perCoreHandleVar;
    uint64_t atomicAddCoreNum;
    uint64_t perCoreHandleIndices;
    uint64_t postAxisSize;
    uint64_t perCoreHandleCol;
    uint64_t logicCoreNum;
    uint64_t isDeterministic;
    uint64_t tailCoreHandleCol;
    uint64_t tailCoreColsLoopSize;
    uint64_t tailCoreColsTailUbFactor;
    uint64_t perCoreHandleRows;
    uint64_t tailCoreHandleRows;
    uint64_t rowsInUb;
    uint64_t deQuantizeCoreNum;
    uint64_t isDeterminTemplate;
    uint64_t dequantizeBranch;
    uint64_t normBlockIndices;
    uint64_t indicesFactor;
    uint64_t normBlockLoop;
    uint64_t tailBlockLoop;
    uint64_t normBlockTail;
    uint64_t tailBlockTail;
    uint64_t sortCoreNum;
    uint64_t rowTileNum;
    uint64_t colTileNum;
    uint64_t normBlockRow;
    uint64_t tailBlockRow;
    uint64_t normBlockCol;
    uint64_t tailBlockCol;
    uint64_t ubFactorRow;
    uint64_t ubFactorCol;
    uint64_t indicesCastMode;
};

inline void InitScatterSubTilingData(uint8_t* tiling, ScatterSubTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ScatterSubTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)          \
    ScatterSubTilingData tiling_data;                     \
    InitScatterSubTilingData(tiling_arg, &tiling_data)

extern "C" __global__ __aicore__ void scatter_sub(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class scatter_sub_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_sub_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_sub_kernel_test TearDown\n" << endl; }
};

// Unsort SIMT addr32 tensor path: TILING_KEY_UNSORT_SIMT_ADDR32_TENSOR = 10000000000333330000UL
TEST_F(scatter_sub_kernel_test, scatter_sub_unsort_simt_addr32_tensor)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 2;
    const uint64_t varShape1 = 3;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterSubTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(yGM, 0, varSize);

    ScatterSubTilingData* tilingData = reinterpret_cast<ScatterSubTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterSubTilingData));
    tilingData->varShape[0] = varShape0;
    tilingData->varShape[1] = varShape1;
    tilingData->blockFactor = 2;
    tilingData->tailBlockFactor = 0;
    tilingData->ubFactor = 2;
    tilingData->indicesSize = 2;
    tilingData->indicesUbFactor = 2;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesUbFactor = 2;
    tilingData->updatesLoopSize = 1;
    tilingData->copyCoreNum = 1;
    tilingData->perCoreHandleVar = varShape0 * varShape1;
    tilingData->atomicAddCoreNum = 1;
    tilingData->perCoreHandleIndices = 2;
    tilingData->postAxisSize = varShape1;
    tilingData->perCoreHandleCol = varShape1;
    tilingData->logicCoreNum = 1;
    tilingData->indicesCastMode = 0;

    ICPU_SET_TILING_KEY(10000000000333330000UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_sub, kCoreNum, varGM, indicesGM, updatesGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Unsort SIMT addr32 scalar path: TILING_KEY_UNSORT_SIMT_ADDR32_SCALAR = 10000000000333331000UL
TEST_F(scatter_sub_kernel_test, scatter_sub_unsort_simt_addr32_scalar)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 1;
    const uint64_t varShape1 = 4096;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 1 * sizeof(int32_t);
    const uint64_t updatesSize = 1 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterSubTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(yGM, 0, varSize);

    ScatterSubTilingData* tilingData = reinterpret_cast<ScatterSubTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterSubTilingData));
    tilingData->varShape[0] = varShape0;
    tilingData->varShape[1] = varShape1;
    tilingData->blockFactor = 1;
    tilingData->tailBlockFactor = 0;
    tilingData->ubFactor = 1;
    tilingData->indicesSize = 1;
    tilingData->indicesUbFactor = 1;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesUbFactor = 1;
    tilingData->updatesLoopSize = 1;
    tilingData->copyCoreNum = 1;
    tilingData->perCoreHandleVar = varShape0 * varShape1;
    tilingData->atomicAddCoreNum = 1;
    tilingData->perCoreHandleIndices = 1;
    tilingData->postAxisSize = varShape1;
    tilingData->perCoreHandleCol = varShape1;
    tilingData->logicCoreNum = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->normBlockRow = 1;
    tilingData->normBlockCol = varShape1;
    tilingData->ubFactorRow = 1;
    tilingData->ubFactorCol = varShape1;
    tilingData->indicesCastMode = 0;

    ICPU_SET_TILING_KEY(10000000000333331000UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_sub, kCoreNum, varGM, indicesGM, updatesGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}