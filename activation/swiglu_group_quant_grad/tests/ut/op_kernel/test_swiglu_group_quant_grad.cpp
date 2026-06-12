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
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "swiglu_group_quant_grad_tiling.h"

using namespace std;

extern "C" __global__ __aicore__ void swiglu_group_quant_grad(
    GM_ADDR gradY_gm, GM_ADDR x_gm, GM_ADDR weight_gm, GM_ADDR yOrigin_gm, GM_ADDR groupIndex_gm,
    GM_ADDR gradX_gm, GM_ADDR gradWeight_gm, GM_ADDR workspace_gm, GM_ADDR tiling_gm);

class SwigluGroupQuantGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SwigluGroupQuantGradTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SwigluGroupQuantGradTest TearDown" << endl;
    }
};

TEST_F(SwigluGroupQuantGradTest, test_fp16_basic)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 128;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(128);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_with_weight_and_y_origin)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 64;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t weightByteSize = tokens * sizeof(float);
    size_t yOriginByteSize = tokens * dimH * sizeof(uint16_t);
    size_t gradWeightByteSize = tokens * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* yOrigin = (uint8_t*)AscendC::GmAlloc(yOriginByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(1);
    tilingData->set_hasYOrigin(1);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(64);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, weight, yOrigin, nullptr, gradX, gradWeight, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(yOrigin);
    AscendC::GmFree(gradX);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_with_clamp_limit)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 128;
    uint32_t dimH = 1024;
    uint32_t dim2H = 2048;
    float clampLimit = 7.0f;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(1);
    tilingData->set_clampLimit(clampLimit);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(128);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_with_group_index)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 256;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    uint32_t groupNum = 16;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t groupIndexByteSize = groupNum * sizeof(int64_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(1);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(groupNum);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(256);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(4);
    tilingData->set_tokensPerCore(64);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, groupIndex, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_bf16_basic)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 128;
    uint32_t dimH = 512;
    uint32_t dim2H = 1024;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(128);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp32_basic)
{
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
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(64);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_split_h_mode)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 32;
    uint32_t dimH = 4096;
    uint32_t dim2H = 8192;
    uint32_t tileH = 2048;
    uint32_t numHTiles = 2;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(0);
    tilingData->set_hasYOrigin(0);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(32);
    tilingData->set_tileH(tileH);
    tilingData->set_numHTiles(numHTiles);
    tilingData->set_totalTiles(numHTiles);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, nullptr, nullptr, nullptr, gradX, nullptr, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(gradX);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp16_full_features)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 64;
    uint32_t dimH = 1024;
    uint32_t dim2H = 2048;
    uint32_t tileH = 512;
    uint32_t numHTiles = 2;
    uint32_t groupNum = 8;
    float clampLimit = 7.0f;
    
    size_t gradYByteSize = tokens * dimH * sizeof(uint16_t);
    size_t xByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t weightByteSize = tokens * sizeof(float);
    size_t yOriginByteSize = tokens * dimH * sizeof(uint16_t);
    size_t groupIndexByteSize = groupNum * sizeof(int64_t);
    size_t gradWeightByteSize = tokens * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* yOrigin = (uint8_t*)AscendC::GmAlloc(yOriginByteSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(1);
    tilingData->set_hasYOrigin(1);
    tilingData->set_hasGroupIndex(1);
    tilingData->set_hasClampLimit(1);
    tilingData->set_clampLimit(clampLimit);
    tilingData->set_groupNum(groupNum);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(64);
    tilingData->set_tileH(tileH);
    tilingData->set_numHTiles(numHTiles);
    tilingData->set_totalTiles(numHTiles);
    tilingData->set_usedCoreNum(4);
    tilingData->set_tokensPerCore(16);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, weight, yOrigin, groupIndex, gradX, gradWeight, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(yOrigin);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(gradX);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluGroupQuantGradTest, test_fp32_with_weight)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t tokens = 32;
    uint32_t dimH = 256;
    uint32_t dim2H = 512;
    
    size_t gradYByteSize = tokens * dimH * sizeof(float);
    size_t xByteSize = tokens * dim2H * sizeof(float);
    size_t weightByteSize = tokens * sizeof(float);
    size_t yOriginByteSize = tokens * dimH * sizeof(float);
    size_t gradWeightByteSize = tokens * sizeof(float);
    size_t gradXByteSize = tokens * dim2H * sizeof(float);
    size_t tilingDataSize = sizeof(optiling::SwigluGroupQuantGradTilingData);
    
    uint8_t* gradY = (uint8_t*)AscendC::GmAlloc(gradYByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* yOrigin = (uint8_t*)AscendC::GmAlloc(yOriginByteSize);
    uint8_t* gradX = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* gradWeight = (uint8_t*)AscendC::GmAlloc(gradWeightByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    uint32_t blockDim = 4;
    
    optiling::SwigluGroupQuantGradTilingData* tilingData = 
        reinterpret_cast<optiling::SwigluGroupQuantGradTilingData*>(tiling);
    tilingData->set_coreNumAll(40);
    tilingData->set_ubSize(196608);
    tilingData->set_totalTokens(tokens);
    tilingData->set_dim2H(dim2H);
    tilingData->set_dimH(dimH);
    tilingData->set_hasWeight(1);
    tilingData->set_hasYOrigin(1);
    tilingData->set_hasGroupIndex(0);
    tilingData->set_hasClampLimit(0);
    tilingData->set_clampLimit(0.0f);
    tilingData->set_groupNum(0);
    tilingData->set_truncValue(tokens);
    tilingData->set_tileTokens(32);
    tilingData->set_tileH(dimH);
    tilingData->set_numHTiles(1);
    tilingData->set_totalTiles(1);
    tilingData->set_usedCoreNum(1);
    tilingData->set_tokensPerCore(tokens);
    
    ICPU_RUN_KF(swiglu_group_quant_grad, blockDim, 
                gradY, x, weight, yOrigin, nullptr, gradX, gradWeight, workspace, tiling);
    
    AscendC::GmFree(gradY);
    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(yOrigin);
    AscendC::GmFree(gradX);
    AscendC::GmFree(gradWeight);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}