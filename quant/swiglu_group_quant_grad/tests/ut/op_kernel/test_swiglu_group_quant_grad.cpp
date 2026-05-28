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
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "tikicpulib.h"
#include "swiglu_group_quant_grad_tiling.h"

using namespace std;

extern "C" __global__ __aicore__ void swiglu_group_quant_grad(GM_ADDR gradY_gm, GM_ADDR x_gm, GM_ADDR topkWeight_gm,
                                                              GM_ADDR yOrigin_gm, GM_ADDR groupIndex_gm, GM_ADDR gradX_gm,
                                                              GM_ADDR gradWeight_gm, GM_ADDR workspace_gm, GM_ADDR tiling_gm);

class SwigluGroupQuantGradTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "SwigluGroupQuantGradTest SetUp" << endl;
    }
    static void TearDownTestCase() {
        cout << "SwigluGroupQuantGradTest TearDown" << endl;
    }
};

TEST_F(SwigluGroupQuantGradTest, test_fp16_basic) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 128;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 0;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 0;
    tilingData->needSplitH = 0;
    tilingData->clampValue = 0.0f;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = dimH;
    tilingData->numHTiles = 1;
    tilingData->totalTiles = 1;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp32_basic) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 64;
    uint32_t dimH = 256;
    uint32_t dim2H = 512;
    
    size_t gradYByteSize = tokens * dimH * sizeof(float);
    size_t xByteSize = tokens * dim2H * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(float);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 0;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 0;
    tilingData->needSplitH = 0;
    tilingData->clampValue = 0.0f;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = dimH;
    tilingData->numHTiles = 1;
    tilingData->totalTiles = 1;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_bf16_basic) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 128;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 0;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 0;
    tilingData->needSplitH = 0;
    tilingData->clampValue = 0.0f;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = dimH;
    tilingData->numHTiles = 1;
    tilingData->totalTiles = 1;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(27);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_with_clamp) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 64;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    float clampValue = 7.0f;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 0;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 1;
    tilingData->needSplitH = 0;
    tilingData->clampValue = clampValue;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = dimH;
    tilingData->numHTiles = 1;
    tilingData->totalTiles = 1;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_with_topk_weight) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 32;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t topkWeightByteSize = tokens * sizeof(float);
    size_t gradWeightByteSize = tokens * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* topkWeight = (uint8_t*)AscendC::GmAlloc(topkWeightByteSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 1;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 0;
    tilingData->needSplitH = 0;
    tilingData->clampValue = 0.0f;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = dimH;
    tilingData->numHTiles = 1;
    tilingData->totalTiles = 1;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, topkWeight, nullptr, nullptr, gradX, gradWeight, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(topkWeight);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_split_h) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 32;
    uint32_t dimH = 4096;
    uint32_t dim2H = 8192;
    uint32_t tileH = 2048;
    uint32_t numHTiles = 2;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 0;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 0;
    tilingData->needSplitH = 1;
    tilingData->clampValue = 0.0f;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = tileH;
    tilingData->numHTiles = numHTiles;
    tilingData->totalTiles = numHTiles;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_full_combo) {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 64;
    uint32_t dimH = 1024;
    uint32_t dim2H = 2048;
    uint32_t tileH = 512;
    uint32_t numHTiles = 2;
    float clampValue = 7.0f;
    
    size_t gradYByteSize = tokens * dimH * sizeof(int16_t);
    size_t xByteSize = tokens * dim2H * sizeof(int16_t);
    size_t topkWeightByteSize = tokens * sizeof(float);
    size_t gradWeightByteSize = tokens * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(int16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* topkWeight = (uint8_t*)AscendC::GmAlloc(topkWeightByteSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(64);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 1;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->coreNumAll = 1;
    tilingData->ubSize = 262144;
    tilingData->totalTokens = tokens;
    tilingData->dim2H = dim2H;
    tilingData->dimH = dimH;
    tilingData->hasTopkWeight = 1;
    tilingData->hasYOrigin = 0;
    tilingData->hasGroupIndex = 0;
    tilingData->hasClamp = 1;
    tilingData->needSplitH = 1;
    tilingData->clampValue = clampValue;
    tilingData->groupNum = 0;
    tilingData->truncValue = tokens;
    tilingData->tileTokens = tokens;
    tilingData->tileH = tileH;
    tilingData->numHTiles = numHTiles;
    tilingData->totalTiles = numHTiles;
    tilingData->usedCoreNum = 1;
    tilingData->tokensPerCore = tokens;
    tilingData->coreTokenStart = 0;
    
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, gradY, x, topkWeight, nullptr, nullptr, gradX, gradWeight, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(topkWeight);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}