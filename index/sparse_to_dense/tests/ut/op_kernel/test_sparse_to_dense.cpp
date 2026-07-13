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

class SparseToDenseTilingData {
public:
    int64_t numDims;
    int64_t normCoreHandleDefaultValues;
    int64_t defaultUbFactor;
    int64_t normBlockTailLoopSize;
    int64_t tailBlockTailLoopSize;
    int64_t normBlockLoop;
    int64_t tailBlockLoop;
    int64_t normCoreHandleSparses;
    int64_t tailCoreHandleSparses;
    int64_t defaultValueUsedCoreNum;
    int64_t sparseUsedCoreNum;
    bool isNeedSyncall;
    bool validateIndices;
};

extern "C" __global__ __aicore__ void sparse_to_dense(
    GM_ADDR indices, GM_ADDR output_shape, GM_ADDR values, GM_ADDR default_value,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class sparse_to_dense_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "sparse_to_dense_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "sparse_to_dense_kernel_test TearDown\n" << endl; }
};

// UINT32 SCALAR path: TILING_KEY=1000001
TEST_F(sparse_to_dense_kernel_test, sparse_to_dense_uint32_scalar)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t numDims = 2;
    const int64_t defaultValSize = 1 * sizeof(float);
    const int64_t indicesSize = 2 * numDims * sizeof(int32_t);
    const int64_t outputShapeSize = numDims * sizeof(int32_t);
    const int64_t valuesSize = 2 * sizeof(float);
    const int64_t ySize = 3 * 4 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SparseToDenseTilingData));
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* outputShapeGM = (uint8_t*)AscendC::GmAlloc(outputShapeSize);
    uint8_t* valuesGM = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* defaultValGM = (uint8_t*)AscendC::GmAlloc(defaultValSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(indicesGM, 0, indicesSize);
    memset(outputShapeGM, 0, outputShapeSize);
    memset(valuesGM, 0, valuesSize);
    memset(defaultValGM, 0, defaultValSize);
    memset(yGM, 0, ySize);

    SparseToDenseTilingData* tilingData = reinterpret_cast<SparseToDenseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SparseToDenseTilingData));
    tilingData->numDims = numDims;
    tilingData->normCoreHandleDefaultValues = 3 * 4;
    tilingData->defaultUbFactor = 1;
    tilingData->normBlockLoop = 1;
    tilingData->normCoreHandleSparses = 2;
    tilingData->defaultValueUsedCoreNum = 1;
    tilingData->sparseUsedCoreNum = 1;
    tilingData->validateIndices = true;

    ICPU_SET_TILING_KEY(1000001);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sparse_to_dense, kCoreNum, indicesGM, outputShapeGM, valuesGM, defaultValGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(defaultValGM);
    AscendC::GmFree(valuesGM);
    AscendC::GmFree(outputShapeGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// UINT32 TENSOR path: TILING_KEY=1000000
TEST_F(sparse_to_dense_kernel_test, sparse_to_dense_uint32_tensor)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t numDims = 2;
    const int64_t defaultValSize = 1 * sizeof(float);
    const int64_t indicesSize = 2 * numDims * sizeof(int32_t);
    const int64_t outputShapeSize = numDims * sizeof(int32_t);
    const int64_t valuesSize = 2 * sizeof(float);
    const int64_t ySize = 3 * 4 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SparseToDenseTilingData));
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* outputShapeGM = (uint8_t*)AscendC::GmAlloc(outputShapeSize);
    uint8_t* valuesGM = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* defaultValGM = (uint8_t*)AscendC::GmAlloc(defaultValSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(indicesGM, 0, indicesSize);
    memset(outputShapeGM, 0, outputShapeSize);
    memset(valuesGM, 0, valuesSize);
    memset(defaultValGM, 0, defaultValSize);
    memset(yGM, 0, ySize);

    SparseToDenseTilingData* tilingData = reinterpret_cast<SparseToDenseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SparseToDenseTilingData));
    tilingData->numDims = numDims;
    tilingData->normCoreHandleDefaultValues = 3 * 4;
    tilingData->defaultUbFactor = 1;
    tilingData->normBlockLoop = 1;
    tilingData->normCoreHandleSparses = 2;
    tilingData->defaultValueUsedCoreNum = 1;
    tilingData->sparseUsedCoreNum = 1;
    tilingData->validateIndices = true;

    ICPU_SET_TILING_KEY(1000000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sparse_to_dense, kCoreNum, indicesGM, outputShapeGM, valuesGM, defaultValGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(defaultValGM);
    AscendC::GmFree(valuesGM);
    AscendC::GmFree(outputShapeGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}