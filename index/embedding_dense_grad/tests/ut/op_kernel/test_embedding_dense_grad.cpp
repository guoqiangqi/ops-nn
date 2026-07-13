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
#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "embedding_dense_grad_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void embedding_dense_grad(
    GM_ADDR grad, GM_ADDR indices, GM_ADDR gradWeight, GM_ADDR workspace, GM_ADDR tiling);

class embedding_dense_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "embedding_dense_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "embedding_dense_grad_test TearDown\n" << endl; }
};

// Full load path: indices <= 1024, FP32, no scale → tilingKey = 104
TEST_F(embedding_dense_grad_test, test_full_load_fp32_int32_no_scale)
{
    int64_t numWeights = 10;
    int64_t embeddingDim = 32;
    int64_t numelIndices = 10;

    size_t gradSize = numelIndices * embeddingDim * sizeof(float);
    size_t indicesSize = numelIndices * sizeof(int32_t);
    size_t gradWeightSize = numWeights * embeddingDim * sizeof(float);
    size_t tilingSize = sizeof(EmbeddingDenseGradSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    EmbeddingDenseGradSimdTilingData tilingData = {};
    tilingData.numWeights = numWeights;
    tilingData.paddingIdx = -1;
    tilingData.scaleGradByFreq = 0;
    tilingData.embeddingDim = embeddingDim;
    tilingData.indicesFactor = static_cast<uint32_t>(numelIndices);
    tilingData.gradFactor = static_cast<uint32_t>(numelIndices * embeddingDim);
    tilingData.loopPerCoreIndice = 1;
    tilingData.loopPerCoreGrad = 1;
    tilingData.loopPerCoreIndiceFreq = 0;
    tilingData.loopPerCoreGradFreq = 0;
    tilingData.embeddingDimPerCore = embeddingDim;
    tilingData.embeddingDimLastCore = embeddingDim;
    tilingData.gradFactorPerRow = static_cast<uint32_t>(embeddingDim);
    tilingData.gradFactorPerRowTail = static_cast<uint32_t>(embeddingDim);
    tilingData.indicesFactorTail = 0;
    tilingData.indicesFactorFreq = 0;
    tilingData.indicesFactorFreqTail = 0;
    tilingData.gradFactorPerRowFreq = 0;
    tilingData.gradFactorPerRowTailFreq = 0;
    tilingData.sortSharedBufSize = 4096;
    tilingData.baseACast = 0;
    tilingData.baseWCast = 0;
    tilingData.cntACast = 0;
    tilingData.cntWCast = 0;
    tilingData.tailACast = 0;
    tilingData.tailWCast = 0;
    tilingData.processBlock = 1;
    tilingData.clearBlock = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(104);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_dense_grad, 1, grad, indices, gradWeight, workspace, tiling);

    AscendC::GmFree(grad);
    AscendC::GmFree(indices);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(tiling);
}

// Full load path: indices <= 1024, FP16, no scale → tilingKey = 102
TEST_F(embedding_dense_grad_test, test_full_load_fp16_int32_no_scale)
{
    int64_t numWeights = 10;
    int64_t embeddingDim = 32;
    int64_t numelIndices = 10;

    size_t gradSize = numelIndices * embeddingDim * sizeof(uint16_t);
    size_t indicesSize = numelIndices * sizeof(int32_t);
    size_t gradWeightSize = numWeights * embeddingDim * sizeof(uint16_t);
    size_t tilingSize = sizeof(EmbeddingDenseGradSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    EmbeddingDenseGradSimdTilingData tilingData = {};
    tilingData.numWeights = numWeights;
    tilingData.paddingIdx = -1;
    tilingData.scaleGradByFreq = 0;
    tilingData.embeddingDim = embeddingDim;
    tilingData.indicesFactor = static_cast<uint32_t>(numelIndices);
    tilingData.gradFactor = static_cast<uint32_t>(numelIndices * embeddingDim);
    tilingData.loopPerCoreIndice = 1;
    tilingData.loopPerCoreGrad = 1;
    tilingData.loopPerCoreIndiceFreq = 0;
    tilingData.loopPerCoreGradFreq = 0;
    tilingData.embeddingDimPerCore = embeddingDim;
    tilingData.embeddingDimLastCore = embeddingDim;
    tilingData.gradFactorPerRow = static_cast<uint32_t>(embeddingDim);
    tilingData.gradFactorPerRowTail = static_cast<uint32_t>(embeddingDim);
    tilingData.indicesFactorTail = 0;
    tilingData.indicesFactorFreq = 0;
    tilingData.indicesFactorFreqTail = 0;
    tilingData.gradFactorPerRowFreq = 0;
    tilingData.gradFactorPerRowTailFreq = 0;
    tilingData.sortSharedBufSize = 4096;
    tilingData.baseACast = 0;
    tilingData.baseWCast = 0;
    tilingData.cntACast = 0;
    tilingData.cntWCast = 0;
    tilingData.tailACast = 0;
    tilingData.tailWCast = 0;
    tilingData.processBlock = 1;
    tilingData.clearBlock = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(102);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_dense_grad, 1, grad, indices, gradWeight, workspace, tiling);

    AscendC::GmFree(grad);
    AscendC::GmFree(indices);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(tiling);
}

// Full load path: indices <= 1024, FP32, scale → tilingKey = 114
TEST_F(embedding_dense_grad_test, test_full_load_fp32_int32_scale)
{
    int64_t numWeights = 10;
    int64_t embeddingDim = 32;
    int64_t numelIndices = 10;

    size_t gradSize = numelIndices * embeddingDim * sizeof(float);
    size_t indicesSize = numelIndices * sizeof(int32_t);
    size_t gradWeightSize = numWeights * embeddingDim * sizeof(float);
    size_t tilingSize = sizeof(EmbeddingDenseGradSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    EmbeddingDenseGradSimdTilingData tilingData = {};
    tilingData.numWeights = numWeights;
    tilingData.paddingIdx = -1;
    tilingData.scaleGradByFreq = 1;
    tilingData.embeddingDim = embeddingDim;
    tilingData.indicesFactor = static_cast<uint32_t>(numelIndices);
    tilingData.gradFactor = static_cast<uint32_t>(numelIndices * embeddingDim);
    tilingData.loopPerCoreIndice = 1;
    tilingData.loopPerCoreGrad = 1;
    tilingData.loopPerCoreIndiceFreq = 0;
    tilingData.loopPerCoreGradFreq = 0;
    tilingData.embeddingDimPerCore = embeddingDim;
    tilingData.embeddingDimLastCore = embeddingDim;
    tilingData.gradFactorPerRow = static_cast<uint32_t>(embeddingDim);
    tilingData.gradFactorPerRowTail = static_cast<uint32_t>(embeddingDim);
    tilingData.indicesFactorTail = 0;
    tilingData.indicesFactorFreq = 0;
    tilingData.indicesFactorFreqTail = 0;
    tilingData.gradFactorPerRowFreq = 0;
    tilingData.gradFactorPerRowTailFreq = 0;
    tilingData.sortSharedBufSize = 4096;
    tilingData.baseACast = 0;
    tilingData.baseWCast = 0;
    tilingData.cntACast = 0;
    tilingData.cntWCast = 0;
    tilingData.tailACast = 0;
    tilingData.tailWCast = 0;
    tilingData.processBlock = 1;
    tilingData.clearBlock = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(114);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_dense_grad, 1, grad, indices, gradWeight, workspace, tiling);

    AscendC::GmFree(grad);
    AscendC::GmFree(indices);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(tiling);
}

// Full load path: indices <= 1024, FP32, INT64, no scale → tilingKey = 804
TEST_F(embedding_dense_grad_test, test_full_load_fp32_int64_no_scale)
{
    int64_t numWeights = 10;
    int64_t embeddingDim = 32;
    int64_t numelIndices = 10;

    size_t gradSize = numelIndices * embeddingDim * sizeof(float);
    size_t indicesSize = numelIndices * sizeof(int64_t);
    size_t gradWeightSize = numWeights * embeddingDim * sizeof(float);
    size_t tilingSize = sizeof(EmbeddingDenseGradSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    EmbeddingDenseGradSimdTilingData tilingData = {};
    tilingData.numWeights = numWeights;
    tilingData.paddingIdx = -1;
    tilingData.scaleGradByFreq = 0;
    tilingData.embeddingDim = embeddingDim;
    tilingData.indicesFactor = static_cast<uint32_t>(numelIndices);
    tilingData.gradFactor = static_cast<uint32_t>(numelIndices * embeddingDim);
    tilingData.loopPerCoreIndice = 1;
    tilingData.loopPerCoreGrad = 1;
    tilingData.loopPerCoreIndiceFreq = 0;
    tilingData.loopPerCoreGradFreq = 0;
    tilingData.embeddingDimPerCore = embeddingDim;
    tilingData.embeddingDimLastCore = embeddingDim;
    tilingData.gradFactorPerRow = static_cast<uint32_t>(embeddingDim);
    tilingData.gradFactorPerRowTail = static_cast<uint32_t>(embeddingDim);
    tilingData.indicesFactorTail = 0;
    tilingData.indicesFactorFreq = 0;
    tilingData.indicesFactorFreqTail = 0;
    tilingData.gradFactorPerRowFreq = 0;
    tilingData.gradFactorPerRowTailFreq = 0;
    tilingData.sortSharedBufSize = 4096;
    tilingData.baseACast = 0;
    tilingData.baseWCast = 0;
    tilingData.cntACast = 0;
    tilingData.cntWCast = 0;
    tilingData.tailACast = 0;
    tilingData.tailWCast = 0;
    tilingData.processBlock = 1;
    tilingData.clearBlock = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(804);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_dense_grad, 1, grad, indices, gradWeight, workspace, tiling);

    AscendC::GmFree(grad);
    AscendC::GmFree(indices);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(tiling);
}

// Full load path: indices <= 1024, BF16, INT32, no scale → tilingKey = 101
TEST_F(embedding_dense_grad_test, test_full_load_bf16_int32_no_scale)
{
    int64_t numWeights = 10;
    int64_t embeddingDim = 32;
    int64_t numelIndices = 10;

    size_t gradSize = numelIndices * embeddingDim * sizeof(uint16_t);
    size_t indicesSize = numelIndices * sizeof(int32_t);
    size_t gradWeightSize = numWeights * embeddingDim * sizeof(uint16_t);
    size_t tilingSize = sizeof(EmbeddingDenseGradSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    EmbeddingDenseGradSimdTilingData tilingData = {};
    tilingData.numWeights = numWeights;
    tilingData.paddingIdx = -1;
    tilingData.scaleGradByFreq = 0;
    tilingData.embeddingDim = embeddingDim;
    tilingData.indicesFactor = static_cast<uint32_t>(numelIndices);
    tilingData.gradFactor = static_cast<uint32_t>(numelIndices * embeddingDim);
    tilingData.loopPerCoreIndice = 1;
    tilingData.loopPerCoreGrad = 1;
    tilingData.loopPerCoreIndiceFreq = 0;
    tilingData.loopPerCoreGradFreq = 0;
    tilingData.embeddingDimPerCore = embeddingDim;
    tilingData.embeddingDimLastCore = embeddingDim;
    tilingData.gradFactorPerRow = static_cast<uint32_t>(embeddingDim);
    tilingData.gradFactorPerRowTail = static_cast<uint32_t>(embeddingDim);
    tilingData.indicesFactorTail = 0;
    tilingData.indicesFactorFreq = 0;
    tilingData.indicesFactorFreqTail = 0;
    tilingData.gradFactorPerRowFreq = 0;
    tilingData.gradFactorPerRowTailFreq = 0;
    tilingData.sortSharedBufSize = 4096;
    tilingData.baseACast = 0;
    tilingData.baseWCast = 0;
    tilingData.cntACast = 0;
    tilingData.cntWCast = 0;
    tilingData.tailACast = 0;
    tilingData.tailWCast = 0;
    tilingData.processBlock = 1;
    tilingData.clearBlock = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_dense_grad, 1, grad, indices, gradWeight, workspace, tiling);

    AscendC::GmFree(grad);
    AscendC::GmFree(indices);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(tiling);
}