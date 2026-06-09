/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define __CCE_UT_TEST__

#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_host/fused_sgd_tiling.h"

using namespace std;

extern "C" __global__ __aicore__ void fused_sgd(
    GM_ADDR params, GM_ADDR grads, GM_ADDR momentum_buffer_list,
    GM_ADDR grad_scale, GM_ADDR found_inf,
    GM_ADDR params_ref, GM_ADDR grads_ref, GM_ADDR momentum_buffer_list_ref,
    GM_ADDR workspace, GM_ADDR tiling);

class FusedSgdKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "FusedSgdKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "FusedSgdKernelTest TearDown" << endl; }
};

TEST_F(FusedSgdKernelTest, test_fp32_basic)
{
    constexpr size_t numElements = 256;
    size_t dataSize = numElements * sizeof(float);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    float* paramsPtr = reinterpret_cast<float*>(paramsBuf);
    float* gradsPtr = reinterpret_cast<float*>(gradsBuf);
    float* momentumPtr = reinterpret_cast<float*>(momentumBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = static_cast<float>(i % 7) * 0.5f;
        gradsPtr[i] = static_cast<float>(i % 5) * 0.1f - 0.2f;
        momentumPtr[i] = static_cast<float>(i % 3) * 0.1f;
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.01f;
    tilingData->momentum = 0.9f;
    tilingData->lr = 0.001f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 0;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 0;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 1;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(FusedSgdKernelTest, test_fp16_basic)
{
    constexpr size_t numElements = 256;
    size_t dataSize = numElements * sizeof(half);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    half* paramsPtr = reinterpret_cast<half*>(paramsBuf);
    half* gradsPtr = reinterpret_cast<half*>(gradsBuf);
    half* momentumPtr = reinterpret_cast<half*>(momentumBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = half(static_cast<float>(i % 7) * 0.5f);
        gradsPtr[i] = half(static_cast<float>(i % 5) * 0.1f - 0.2f);
        momentumPtr[i] = half(static_cast<float>(i % 3) * 0.1f);
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.01f;
    tilingData->momentum = 0.9f;
    tilingData->lr = 0.001f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 0;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 0;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 1;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(FusedSgdKernelTest, test_fp16_nesterov)
{
    constexpr size_t numElements = 64;
    size_t dataSize = numElements * sizeof(half);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    half* paramsPtr = reinterpret_cast<half*>(paramsBuf);
    half* gradsPtr = reinterpret_cast<half*>(gradsBuf);
    half* momentumPtr = reinterpret_cast<half*>(momentumBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = half(static_cast<float>(i % 13) * 0.2f + 0.5f);
        gradsPtr[i] = half(static_cast<float>(i % 7) * 0.05f - 0.15f);
        momentumPtr[i] = half(static_cast<float>(i % 5) * 0.1f);
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.01f;
    tilingData->momentum = 0.9f;
    tilingData->lr = 0.001f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 1;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 0;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 1;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(FusedSgdKernelTest, test_fp16_no_momentum)
{
    constexpr size_t numElements = 128;
    size_t dataSize = numElements * sizeof(half);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    half* paramsPtr = reinterpret_cast<half*>(paramsBuf);
    half* gradsPtr = reinterpret_cast<half*>(gradsBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = half(static_cast<float>(i % 11) * 0.3f - 1.0f);
        gradsPtr[i] = half(static_cast<float>(i % 3) * 0.2f);
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.0f;
    tilingData->momentum = 0.0f;
    tilingData->lr = 0.01f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 0;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 1;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 0;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(FusedSgdKernelTest, test_fp32_no_momentum)
{
    constexpr size_t numElements = 128;
    size_t dataSize = numElements * sizeof(float);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    float* paramsPtr = reinterpret_cast<float*>(paramsBuf);
    float* gradsPtr = reinterpret_cast<float*>(gradsBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = static_cast<float>(i % 11) * 0.3f - 1.0f;
        gradsPtr[i] = static_cast<float>(i % 3) * 0.2f;
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.0f;
    tilingData->momentum = 0.0f;
    tilingData->lr = 0.01f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 0;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 1;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 0;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(FusedSgdKernelTest, test_fp32_nesterov)
{
    constexpr size_t numElements = 64;
    size_t dataSize = numElements * sizeof(float);
    size_t tilingSize = sizeof(FusedSgdTilingData);
    uint32_t blockDim = 1;

    uint8_t* paramsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradScaleBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* foundInfBuf = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* paramsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradsRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* momentumRefBuf = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    float* paramsPtr = reinterpret_cast<float*>(paramsBuf);
    float* gradsPtr = reinterpret_cast<float*>(gradsBuf);
    float* momentumPtr = reinterpret_cast<float*>(momentumBuf);
    for (size_t i = 0; i < numElements; i++) {
        paramsPtr[i] = static_cast<float>(i % 13) * 0.2f + 0.5f;
        gradsPtr[i] = static_cast<float>(i % 7) * 0.05f - 0.15f;
        momentumPtr[i] = static_cast<float>(i % 5) * 0.1f;
    }

    FusedSgdTilingData* tilingData = reinterpret_cast<FusedSgdTilingData*>(tiling);
    tilingData->weightDecay = 0.01f;
    tilingData->momentum = 0.9f;
    tilingData->lr = 0.001f;
    tilingData->dampening = 0.0f;
    tilingData->nesterov = 1;
    tilingData->maximize = 0;
    tilingData->isFirstStep = 0;
    tilingData->useGradScale = 0;
    tilingData->useMomentum = 1;
    tilingData->tensorNum = 1;
    tilingData->tensorsPerCore = 1;
    tilingData->usedCoreNum = 1;
    tilingData->coreCalcMax = numElements;
    // tilingData->perTensorSizes[0] = numElements;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(fused_sgd, blockDim,
                paramsBuf, gradsBuf, momentumBuf,
                gradScaleBuf, foundInfBuf,
                paramsRefBuf, gradsRefBuf, momentumRefBuf,
                workspace, tiling);

    AscendC::GmFree(paramsBuf);
    AscendC::GmFree(gradsBuf);
    AscendC::GmFree(momentumBuf);
    AscendC::GmFree(gradScaleBuf);
    AscendC::GmFree(foundInfBuf);
    AscendC::GmFree(paramsRefBuf);
    AscendC::GmFree(gradsRefBuf);
    AscendC::GmFree(momentumRefBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
