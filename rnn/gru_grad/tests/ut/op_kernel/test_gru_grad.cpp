/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gru_grad.cpp
 * \brief GruGrad op_kernel UT (ascend910B1).
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_gru_grad_tiling_def.h"
#include "data_utils.h"

using namespace std;

// GruGrad kernel 入口签名 (与 op_kernel/gru_grad.cpp 一致)
// extern "C" __global__ __aicore__ void gru_grad(
//     GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
//     GM_ADDR init_h, GM_ADDR output_h,
//     GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
//     GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
//     GM_ADDR dx, GM_ADDR dh_prev,
//     GM_ADDR dw_input, GM_ADDR dw_hidden,
//     GM_ADDR db_input, GM_ADDR db_hidden,
//     GM_ADDR workspace, GM_ADDR gruGradTiling);

class GruGradKernel : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "GruGrad Kernel SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "GruGrad Kernel TearDown\n" << endl; }
};

struct GruGradBuffers {
    uint8_t* x = nullptr;
    uint8_t* wInput = nullptr;
    uint8_t* wHidden = nullptr;
    uint8_t* initH = nullptr;
    uint8_t* outputH = nullptr;
    uint8_t* resetGate = nullptr;
    uint8_t* updateGate = nullptr;
    uint8_t* newGate = nullptr;
    uint8_t* hN = nullptr;
    uint8_t* dy = nullptr;
    uint8_t* dh = nullptr;
    uint8_t* dx = nullptr;
    uint8_t* dhPrev = nullptr;
    uint8_t* dwInput = nullptr;
    uint8_t* dwHidden = nullptr;
    uint8_t* dbInput = nullptr;
    uint8_t* dbHidden = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* tiling = nullptr;
};

template <typename T>
void FillBufferFast(uint8_t* buffer, size_t size, T value)
{
    if (buffer == nullptr || size == 0) {
        return;
    }
    T* ptr = reinterpret_cast<T*>(buffer);
    size_t count = size / sizeof(T);
    ptr[0] = value;
    size_t filled = 1;
    while (filled < count) {
        size_t copyCount = std::min(filled, count - filled);
        std::memcpy(ptr + filled, ptr, copyCount * sizeof(T));
        filled += copyCount;
    }
}

template <typename T>
void AllocateBuffers(GruGradBuffers& buffers, uint64_t batchSize, uint64_t timeStep, uint64_t inputSize,
                     uint64_t hiddenSize, uint64_t workspaceSize)
{
    size_t xBits = batchSize * inputSize * timeStep * sizeof(T);
    size_t hBits = batchSize * timeStep * hiddenSize * sizeof(T);
    size_t inithBits = batchSize * hiddenSize * sizeof(T);
    size_t wIBits = 3 * hiddenSize * inputSize * sizeof(T);
    size_t wHBits = 3 * hiddenSize * hiddenSize * sizeof(T);
    size_t bBits = 3 * hiddenSize * sizeof(T);

    buffers.x = (uint8_t*)AscendC::GmAlloc(xBits);
    buffers.wInput = (uint8_t*)AscendC::GmAlloc(wIBits);
    buffers.wHidden = (uint8_t*)AscendC::GmAlloc(wHBits);
    buffers.initH = (uint8_t*)AscendC::GmAlloc(inithBits);
    buffers.outputH = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.resetGate = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.updateGate = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.newGate = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.hN = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.dy = (uint8_t*)AscendC::GmAlloc(hBits);
    buffers.dh = (uint8_t*)AscendC::GmAlloc(inithBits);
    buffers.dx = (uint8_t*)AscendC::GmAlloc(xBits);
    buffers.dhPrev = (uint8_t*)AscendC::GmAlloc(inithBits);
    buffers.dwInput = (uint8_t*)AscendC::GmAlloc(wIBits);
    buffers.dwHidden = (uint8_t*)AscendC::GmAlloc(wHBits);
    buffers.dbInput = (uint8_t*)AscendC::GmAlloc(bBits);
    buffers.dbHidden = (uint8_t*)AscendC::GmAlloc(bBits);
    buffers.workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    buffers.tiling = (uint8_t*)AscendC::GmAlloc(sizeof(GruGradTilingDataTest));
}

void FreeBuffers(GruGradBuffers& buffers)
{
    AscendC::GmFree(buffers.x);
    AscendC::GmFree(buffers.wInput);
    AscendC::GmFree(buffers.wHidden);
    AscendC::GmFree(buffers.initH);
    AscendC::GmFree(buffers.outputH);
    AscendC::GmFree(buffers.resetGate);
    AscendC::GmFree(buffers.updateGate);
    AscendC::GmFree(buffers.newGate);
    AscendC::GmFree(buffers.hN);
    AscendC::GmFree(buffers.dy);
    AscendC::GmFree(buffers.dh);
    AscendC::GmFree(buffers.dx);
    AscendC::GmFree(buffers.dhPrev);
    AscendC::GmFree(buffers.dwInput);
    AscendC::GmFree(buffers.dwHidden);
    AscendC::GmFree(buffers.dbInput);
    AscendC::GmFree(buffers.dbHidden);
    AscendC::GmFree(buffers.workspace);
    AscendC::GmFree(buffers.tiling);
}

void InitTCubeTiling(TCubeTiling* tiling, uint64_t m, uint64_t n, uint64_t k)
{
    tiling->usedCoreNum = 1;
    tiling->M = m;
    tiling->N = n;
    tiling->Ka = k;
    tiling->Kb = k;
    tiling->singleCoreM = m;
    tiling->singleCoreN = n;
    tiling->singleCoreK = k;
    tiling->baseM = m;
    tiling->baseN = n;
    tiling->baseK = k;
    tiling->depthA1 = 1;
    tiling->depthB1 = 1;
    tiling->depthAL1CacheUB = 0;
    tiling->depthBL1CacheUB = 0;
    tiling->stepM = 1;
    tiling->stepN = 1;
    tiling->isBias = 0;
    tiling->transLength = 0;
    tiling->iterateOrder = 0;
    tiling->shareMode = 0;
    tiling->shareL1Size = 4608;
    tiling->shareL0CSize = 2048;
    tiling->shareUbSize = 0;
    tiling->batchM = 1;
    tiling->batchN = 1;
    tiling->singleBatchM = 1;
    tiling->singleBatchN = 1;
    tiling->stepKa = 1;
    tiling->stepKb = 1;
    tiling->dbL0A = 2;
    tiling->dbL0B = 2;
    tiling->dbL0C = 1;
    tiling->ALayoutInfoB = 0;
    tiling->ALayoutInfoS = 0;
    tiling->ALayoutInfoN = 0;
    tiling->ALayoutInfoG = 0;
    tiling->ALayoutInfoD = 0;
    tiling->BLayoutInfoB = 0;
    tiling->BLayoutInfoS = 0;
    tiling->BLayoutInfoN = 0;
    tiling->BLayoutInfoG = 0;
    tiling->BLayoutInfoD = 0;
    tiling->CLayoutInfoB = 0;
    tiling->CLayoutInfoS1 = 0;
    tiling->CLayoutInfoN = 0;
    tiling->CLayoutInfoG = 0;
    tiling->CLayoutInfoS2 = 0;
    tiling->BatchNum = 0;
}

void InitDefaultTiling(GruGradTilingDataTest* tiling, uint64_t batchSize, uint64_t inputSize, uint64_t hiddenSize)
{
    tiling->ubSize = 196352;
    tiling->timeStep = 1;
    tiling->batch = batchSize;
    tiling->inputSize = inputSize;
    tiling->hiddenSize = hiddenSize;
    tiling->isBias = 1;
    tiling->isSeqLength = 0;

    tiling->singleCoreM = 1;
    tiling->singleCoreMTail = 1;
    tiling->singleCoreN = hiddenSize;
    tiling->singleCoreNTail = hiddenSize;
    tiling->baseN = hiddenSize;
    tiling->baseM = 160;
    tiling->mCnt = batchSize;
    tiling->nCnt = 1;

    tiling->singleCoreReduceN = hiddenSize;
    tiling->singleCoreReduceNTail = hiddenSize;
    tiling->baseReduceN = hiddenSize;
    tiling->nReduceCnt = 2;
    tiling->maxReduceNumOnce = 3052;
    tiling->reduceBlockSize = batchSize;

    tiling->direction = 0;
    tiling->inputSizeAligned = 16;
    tiling->hiddenSizeAligned = 16;
    tiling->oneLineAligned = 32;

    auto* dxhInput = &tiling->dxhInputTiling;
    dxhInput->taskNum = batchSize;
    dxhInput->copyMLines = 1;
    dxhInput->copyMLinesTail = 1;
    dxhInput->nLoop = 1;
    dxhInput->copyNLength = 48832;
    dxhInput->copyNLengthTail = 16;
    dxhInput->splitTaskPerCore = 0;
    dxhInput->splitPreCore = batchSize;

    auto* dxhHidden = &tiling->dxhHiddenTiling;
    dxhHidden->taskNum = batchSize;
    dxhHidden->copyMLines = 1;
    dxhHidden->copyMLinesTail = 1;
    dxhHidden->nLoop = 1;
    dxhHidden->copyNLength = 48832;
    dxhHidden->copyNLengthTail = 16;
    dxhHidden->splitTaskPerCore = 0;
    dxhHidden->splitPreCore = batchSize;

    auto* xhInput = &tiling->xhInputTiling;
    xhInput->taskNum = batchSize;
    xhInput->copyMLines = 1;
    xhInput->copyMLinesTail = 1;
    xhInput->nLoop = 1;
    xhInput->copyNLength = 32560;
    xhInput->copyNLengthTail = 16;
    xhInput->splitTaskPerCore = 0;
    xhInput->splitPreCore = batchSize;

    auto* xhHidden = &tiling->xhHiddenTiling;
    xhHidden->taskNum = batchSize;
    xhHidden->copyMLines = 1;
    xhHidden->copyMLinesTail = 1;
    xhHidden->nLoop = 1;
    xhHidden->copyNLength = 32560;
    xhHidden->copyNLengthTail = 16;
    xhHidden->splitTaskPerCore = 0;
    xhHidden->splitPreCore = batchSize;

    // MM1 dgateMM: [B,3H]×[3H,H]=[B,H]
    InitTCubeTiling(&tiling->dgateMMParam, batchSize, hiddenSize, 3 * hiddenSize);
    // MM2a dwIhMM: [3H,TB]^T×[TB,I]=[3H,I] -> M=3H,N=I,K=TB
    InitTCubeTiling(&tiling->dwIhMMParam, 3 * hiddenSize, inputSize, batchSize);
    // MM2b dwHhMM: [3H,TB]^T×[TB,H]=[3H,H] -> M=3H,N=H,K=TB
    InitTCubeTiling(&tiling->dwHhMMParam, 3 * hiddenSize, hiddenSize, batchSize);
    // MM3 dxMM: [TB,3H]×[3H,I]=[TB,I]
    InitTCubeTiling(&tiling->dxMMParam, batchSize, inputSize, 3 * hiddenSize);
}

template <typename T>
void TestGruGradKernel(uint64_t batchSize, uint64_t timeStep, uint64_t inputSize, uint64_t hiddenSize,
                       uint64_t workspaceSize, uint64_t blockDim, uint64_t tilingKey)
{
    GruGradBuffers buffers;
    AllocateBuffers<T>(buffers, batchSize, timeStep, inputSize, hiddenSize, workspaceSize);

    T one = 1.0;
    FillBufferFast<T>(buffers.x, batchSize * inputSize * timeStep * sizeof(T), one);
    FillBufferFast<T>(buffers.wInput, 3 * hiddenSize * inputSize * sizeof(T), one);
    FillBufferFast<T>(buffers.wHidden, 3 * hiddenSize * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.initH, batchSize * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.outputH, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.resetGate, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.updateGate, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.newGate, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.hN, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.dy, batchSize * timeStep * hiddenSize * sizeof(T), one);
    FillBufferFast<T>(buffers.dh, batchSize * hiddenSize * sizeof(T), one);

    GruGradTilingDataTest* tilingData = reinterpret_cast<GruGradTilingDataTest*>(buffers.tiling);
    InitDefaultTiling(tilingData, batchSize, inputSize, hiddenSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(gru_grad, blockDim, buffers.x, buffers.wInput, buffers.wHidden, buffers.initH, buffers.outputH,
                buffers.resetGate, buffers.updateGate, buffers.newGate, buffers.hN, buffers.dy, buffers.dh, nullptr,
                buffers.dx, buffers.dhPrev, buffers.dwInput, buffers.dwHidden, buffers.dbInput, buffers.dbHidden,
                buffers.workspace, buffers.tiling);

    FreeBuffers(buffers);
}

TEST_F(GruGradKernel, gru_grad_case_float_0)
{
    uint64_t workspaceSize = 0;
    uint64_t blockDim = 1;
    uint64_t tilingKey = 0;
    TestGruGradKernel<float>(1, 1, 16, 8, workspaceSize, blockDim, tilingKey);
}

TEST_F(GruGradKernel, gru_grad_case_float_1)
{
    uint64_t workspaceSize = 0;
    uint64_t blockDim = 1;
    uint64_t tilingKey = 0;
    TestGruGradKernel<float>(4, 2, 16, 8, workspaceSize, blockDim, tilingKey);
}
