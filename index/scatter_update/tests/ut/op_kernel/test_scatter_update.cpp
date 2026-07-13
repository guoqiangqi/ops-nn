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

static constexpr int64_t CORE_TYPE = 4;

class ScatterUpdateTilingData {
public:
    uint64_t varShape[2];
    uint64_t indicesSize;
    uint64_t normBlockIndices;
    uint64_t tailBlockIndices;
    uint64_t indicesFactor;
    uint64_t normBlockLoop;
    uint64_t tailBlockLoop;
    uint64_t normBlockTail;
    uint64_t tailBlockTail;
    uint64_t rowTotal;
    uint64_t colTotal;
    uint64_t rowBase;
    uint64_t colBase;
    uint64_t rowTail;
    uint64_t colTail;
    uint64_t rowTileNum;
    uint64_t colTileNum;
    uint64_t usedCoreNum;
    uint64_t normBlockColNum;
    uint64_t normBlockRowNum;
    uint64_t tailBlockColNum;
    uint64_t tailBlockRowNum;
    uint64_t normNeedSplitRow;
    uint64_t tailNeedSplitRow;
    uint64_t processRowPerUb;
    uint64_t simdProcessRowPerUb[CORE_TYPE];
    uint64_t rowLoopByUb[CORE_TYPE];
    uint64_t processRowTail[CORE_TYPE];
    uint64_t indicesUbFactor;
    uint64_t simdIndicesUbFactor[CORE_TYPE];
    uint64_t updateUbSize;
    uint64_t simdUpdateUbSize[CORE_TYPE];
    uint64_t processColPerUb;
    uint64_t simdProcessColPerUb[CORE_TYPE];
    uint64_t colLoopByUb;
    uint64_t simdColLoopByUb[CORE_TYPE];
    uint64_t processColTail;
    uint64_t simdProcessColTail[CORE_TYPE];
    uint64_t indicesBatchCopySizeAlign;
    uint64_t varStride;
    uint64_t updateColUbFactor;
    uint64_t indicesLoopSize;
    uint64_t indicesTailLoopNum;
    uint64_t updatesNormBlockLoop;
    uint64_t updatesTailBlockLoop;
    uint64_t updatesNormBlockTailLoopSize;
    uint64_t updatesTailBlockTailLoopSize;
    uint64_t maskNormBlockLen;
    uint64_t maskTailBlockLen;
    uint64_t indicesCastMode;
    int32_t rowFormerNum;
    int32_t colFormerNum;
    bool coreNeedSplitRow[CORE_TYPE];
    bool isIndicesSizeInt64;
};

extern "C" __global__ __aicore__ void scatter_update(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling);

class scatter_update_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_update_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_update_kernel_test TearDown\n" << endl; }
};

// SIMT addr32 tensor unsort: TILING_KEY_SIMT_ADDR32_TENSOR = 10000000000333330000UL
TEST_F(scatter_update_kernel_test, scatter_update_simt_addr32_tensor)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 2;
    const uint64_t varShape1 = 3;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterUpdateTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* varRefGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(varRefGM, 0, varSize);

    ScatterUpdateTilingData* tilingData = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterUpdateTilingData));
    tilingData->varShape[0] = varShape0;
    tilingData->varShape[1] = varShape1;
    tilingData->indicesSize = 2;
    tilingData->normBlockIndices = 2;
    tilingData->indicesFactor = 2;
    tilingData->normBlockLoop = 1;
    tilingData->normBlockTail = 0;
    tilingData->rowTotal = varShape0;
    tilingData->colTotal = varShape1;
    tilingData->rowBase = varShape0;
    tilingData->colBase = varShape1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->normBlockColNum = 1;
    tilingData->normBlockRowNum = 1;
    tilingData->normNeedSplitRow = 0;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesNormBlockLoop = 1;
    tilingData->updatesNormBlockTailLoopSize = 2;
    tilingData->indicesCastMode = 0;
    tilingData->isIndicesSizeInt64 = false;

    ICPU_SET_TILING_KEY(10000000000333330000UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_update, kCoreNum, varGM, indicesGM, updatesGM, varRefGM, workspace, tiling);

    AscendC::GmFree(varRefGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_DETERMINISTIC_SPLITCOL: TILING_KEY_DETERMINISTIC_SIMD_SPLITCOL = 10000000010333330010UL
TEST_F(scatter_update_kernel_test, scatter_update_deterministic_simd_splitcol)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 2;
    const uint64_t varShape1 = 3;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterUpdateTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* varRefGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(varRefGM, 0, varSize);

    ScatterUpdateTilingData* tilingData = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterUpdateTilingData));
    tilingData->varShape[0] = varShape0;
    tilingData->varShape[1] = varShape1;
    tilingData->indicesSize = 2;
    tilingData->normBlockIndices = 2;
    tilingData->indicesFactor = 2;
    tilingData->normBlockLoop = 1;
    tilingData->normBlockTail = 0;
    tilingData->rowTotal = varShape0;
    tilingData->colTotal = varShape1;
    tilingData->rowBase = varShape0;
    tilingData->colBase = varShape1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->normBlockColNum = 1;
    tilingData->normBlockRowNum = 1;
    tilingData->normNeedSplitRow = 0;
    tilingData->processRowPerUb = 2;
    tilingData->processColPerUb = varShape1;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesNormBlockLoop = 1;
    tilingData->updatesNormBlockTailLoopSize = 2;
    tilingData->indicesCastMode = 0;
    tilingData->isIndicesSizeInt64 = false;

    ICPU_SET_TILING_KEY(10000000010333330010UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_update, kCoreNum, varGM, indicesGM, updatesGM, varRefGM, workspace, tiling);

    AscendC::GmFree(varRefGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}