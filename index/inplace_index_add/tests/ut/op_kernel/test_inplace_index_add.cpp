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
 * \file test_inplace_index_add.cpp
 * \brief
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include <cstring>
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "inplace_index_add_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void inplace_index_add(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR alpha,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling);

class inplace_index_add_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "inplace_index_add_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "inplace_index_add_test TearDown\n" << endl; }
};

// SIMT path, uint32 indices, FP32, no alpha, contiguous indices: key=100000
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_simt_uint32_fp32_contiguous)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimtTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.ubFactor = 256;
    tilingData.colUbFactor = 256;
    tilingData.indicesStride = 1;
    tilingData.indicesUbFactor = 256;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(IIA_UINT32_FP32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT path, uint32 indices, FP16, no alpha, contiguous indices: key=100001
// var: FP16 shape [4,3], indices: INT32 shape [2], updates: FP16 shape [2,3]
TEST_F(inplace_index_add_test, test_simt_uint32_fp16_contiguous)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(uint16_t);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(uint16_t);
    size_t alphaSize = sizeof(uint16_t);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimtTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.ubFactor = 256;
    tilingData.colUbFactor = 256;
    tilingData.indicesStride = 1;
    tilingData.indicesUbFactor = 256;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(IIA_UINT32_FP16);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT path, uint32 indices, FP32, with alpha, contiguous: key=101000
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_simt_with_alpha_uint32_fp32)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    float alphaVal = 1.0f;
    memcpy(alpha, &alphaVal, alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimtTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.ubFactor = 256;
    tilingData.colUbFactor = 256;
    tilingData.indicesStride = 1;
    tilingData.indicesUbFactor = 256;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(IIA_WITH_ALPHA_UINT32_FP32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD Sort path: key=200000
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_simd_sort)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimdSortTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimdSortTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.usedCoreNumBefore = 1;
    tilingData.ubIndexFactor = 256;
    tilingData.afterAxisFactor = 256;
    tilingData.eachCoreIndexCount = updatesInAxis;
    tilingData.tailCoreIndexCount = 0;
    tilingData.mainCoreIndicesLoop = 1;
    tilingData.tailCoreIndicesLoop = 0;
    tilingData.mainCoreTailIndices = 0;
    tilingData.tailCoreTailIndices = 0;
    tilingData.eachCorePreAxisCount = preAxis;
    tilingData.tailCorePreAxisCount = 0;
    tilingData.updateLoopSize = 1;
    tilingData.updateTailNum = 0;
    tilingData.indicesLoopSize = 1;
    tilingData.indiceAxisTailNum = 0;
    tilingData.eachCoreAfterAxisCount = afterAxis;
    tilingData.tailCoreAfterAxisCount = 0;
    tilingData.tailUpdateLoopSize = 0;
    tilingData.tailUpdateAxisNum = 0;
    tilingData.isSplitPreAxis = 0;
    tilingData.isSplitAfterAxis = 0;
    tilingData.isSplitIndicesAxis = 0;
    tilingData.isWithAlpha = 0;
    tilingData.indicesStride = 1;
    tilingData.indicesCastMode = 0;
    tilingData.isProcessSingleRow = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(TEMPLATE_SIMD_SORT);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Determinstic path: key=300000 (DETERMINSTIC_FLOAT32)
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_determinstic_fp32)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddDeterminsticTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddDeterminsticTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.usedCoreNumBefore = 1;
    tilingData.usedCoreNumAfter = 1;
    tilingData.ubIndexFactor = 256;
    tilingData.afterAxisFactor = 256;
    tilingData.ubVarOptiFactor = 256;
    tilingData.eachCorePreAxisCount = preAxis;
    tilingData.tailCorePreAxisCount = 0;
    tilingData.updateLoopSize = 1;
    tilingData.updateTailNum = 0;
    tilingData.indicesLoopSize = 1;
    tilingData.indiceAxisTailNum = 0;
    tilingData.isSplitPreAxis = 0;
    tilingData.eachCoreAfterAxisCount = afterAxis;
    tilingData.tailCoreAfterAxisCount = 0;
    tilingData.tailUpdateLoopSize = 0;
    tilingData.tailUpdateAxisNum = 0;
    tilingData.isSplitAfterAxis = 0;
    tilingData.ubQuantaIndxFactor = 256;
    tilingData.ubVarFactor = 256;
    tilingData.eachCoreIndexCount = updatesInAxis;
    tilingData.tailCoreIndexCount = 0;
    tilingData.eachCoreVarCount = varInAxis;
    tilingData.tailCoreVarCount = 0;
    tilingData.isWithAlpha = 0;
    tilingData.isDeterminstic = 1;
    tilingData.isOpti = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(DETERMINSTIC_FLOAT32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path: key=400000 (TEMPLATE_SIMD)
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_simd)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimdTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.ubFactor = 256;
    tilingData.usedCoreNumBefore = 1;
    tilingData.ubIndexFactor = 256;
    tilingData.afterAxisFactor = 256;
    tilingData.eachCoreIndexCount = updatesInAxis;
    tilingData.tailCoreIndexCount = 0;
    tilingData.mainCoreIndicesLoop = 1;
    tilingData.tailCoreIndicesLoop = 0;
    tilingData.mainCoreTailIndices = 0;
    tilingData.tailCoreTailIndices = 0;
    tilingData.eachCorePreAxisCount = preAxis;
    tilingData.tailCorePreAxisCount = 0;
    tilingData.updateLoopSize = 1;
    tilingData.updateTailNum = 0;
    tilingData.indicesLoopSize = 1;
    tilingData.indiceAxisTailNum = 0;
    tilingData.isSplitPreAxis = 0;
    tilingData.eachCoreAfterAxisCount = afterAxis;
    tilingData.tailCoreAfterAxisCount = 0;
    tilingData.tailUpdateLoopSize = 0;
    tilingData.tailUpdateAxisNum = 0;
    tilingData.isSplitAfterAxis = 0;
    tilingData.isSplitIndicesAxis = 0;
    tilingData.isWithAlpha = 0;
    tilingData.indicesStride = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(TEMPLATE_SIMD);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT Sort path, uint32, no alpha: key=500000 (TEMPLATE_SIMT_SORT_UINT32_NO_ALPHA)
// var: FP32 shape [4,3], indices: INT32 shape [2], updates: FP32 shape [2,3]
TEST_F(inplace_index_add_test, test_simt_sort_uint32_no_alpha)
{
    int64_t preAxis = 1;
    int64_t varInAxis = 4;
    int64_t updatesInAxis = 2;
    int64_t afterAxis = 3;

    size_t varSize = preAxis * varInAxis * afterAxis * sizeof(float);
    size_t indicesSize = updatesInAxis * sizeof(int32_t);
    size_t updatesSize = preAxis * updatesInAxis * afterAxis * sizeof(float);
    size_t alphaSize = sizeof(float);
    size_t outputSize = varSize;
    size_t tilingSize = sizeof(InplaceIndexAddSimtSortTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(alphaSize);
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    InplaceIndexAddSimtSortTilingData tilingData = {};
    tilingData.preAxis = preAxis;
    tilingData.varInAxis = varInAxis;
    tilingData.updatesInAxis = updatesInAxis;
    tilingData.afterAxis = afterAxis;
    tilingData.indicesUbFactor = 256;
    tilingData.indicesLoopSize = 1;
    tilingData.indiceAxisTailNum = 0;
    tilingData.tailBlockIndicesLoopSize = 0;
    tilingData.eachCoreIndexCount = updatesInAxis;
    tilingData.sortShareBufSize = 64 * 1024;
    tilingData.normalUpdatesPreNum = preAxis;
    tilingData.tailUpdatesPreNum = 0;
    tilingData.updatesPreLoop = 1;
    tilingData.usedCoreNum = 1;
    tilingData.indicesStride = 1;
    tilingData.indicesCastMode = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(TEMPLATE_SIMT_SORT_UINT32_NO_ALPHA);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(inplace_index_add, 1, var, indices, updates, alpha, var_out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(alpha);
    AscendC::GmFree(var_out);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}