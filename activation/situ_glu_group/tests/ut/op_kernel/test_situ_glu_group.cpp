/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void situ_glu_group(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y,
                                                     GM_ADDR workspace, GM_ADDR tiling);

namespace {
class SituGluGroupKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluGroupKernelTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SituGluGroupKernelTest TearDown" << std::endl; }
};

void FillSituGluGroupTiling(SituGluGroupTilingData* tilingData, int64_t bs, int64_t d, uint32_t coreNum, float beta,
                            float linearBeta, int64_t activateLeft)
{
    int64_t splitD = d / 2;
    tilingData->dimBatchSize = bs;
    tilingData->dim2H = d;
    tilingData->splitD = splitD;
    tilingData->rowOfFormerBlock = 1;
    tilingData->rowOfTailBlock = 1;
    tilingData->rowLoopOfFormerBlock = 1;
    tilingData->rowLoopOfTailBlock = 1;
    tilingData->rowFactor = 1;
    tilingData->tailRowFactorOfFormerBlock = 1;
    tilingData->tailRowFactorOfTailBlock = 1;
    tilingData->dLoop = 1;
    tilingData->dFactor = splitD;
    tilingData->tailDFactor = splitD;
    tilingData->beta = beta;
    tilingData->linearBeta = linearBeta;
    tilingData->activateLeft = activateLeft;
    tilingData->g = 0;
    tilingData->ubSize = 253952;
    tilingData->gLoop = 0;
    tilingData->gFactor = 0;
    tilingData->tailGFactor = 0;
    tilingData->coreNumAll = coreNum;
}

// Run situ_glu_group (arch35) with optional weight / group_index, one row per core.
void RunKernel(int64_t bs, int64_t d, bool withWeight, int64_t gLen, float beta, float linearBeta, int64_t activateLeft)
{
    int64_t splitD = d / 2;
    uint32_t blockDim = static_cast<uint32_t>(bs);

    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bs * d * sizeof(half)));
    uint8_t* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bs * splitD * sizeof(half)));
    uint8_t* weight = withWeight ? reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bs * sizeof(float))) : nullptr;
    uint8_t* groupIndex = (gLen > 0) ? reinterpret_cast<uint8_t*>(AscendC::GmAlloc(gLen * sizeof(int64_t))) : nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SituGluGroupTilingData)));

    if (groupIndex != nullptr) {
        // count mode: fill group_index so its sum equals bs (all rows are produced).
        auto* gi = reinterpret_cast<int64_t*>(groupIndex);
        for (int64_t i = 0; i < gLen; i++) {
            gi[i] = 0;
        }
        gi[gLen - 1] = bs;
    }

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* tilingData = reinterpret_cast<SituGluGroupTilingData*>(tiling);
    FillSituGluGroupTiling(tilingData, bs, d, blockDim, beta, linearBeta, activateLeft);
    if (groupIndex != nullptr) {
        tilingData->g = gLen;
        tilingData->gLoop = 1;
        tilingData->gFactor = gLen;
        tilingData->tailGFactor = gLen;
    }

    ICPU_SET_TILING_KEY(1000);
    ICPU_RUN_KF(situ_glu_group, blockDim, x, weight, groupIndex, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    if (weight != nullptr) {
        AscendC::GmFree(weight);
    }
    if (groupIndex != nullptr) {
        AscendC::GmFree(groupIndex);
    }
    AscendC::GmFree(tiling);
}

TEST_F(SituGluGroupKernelTest, basic_fp16) { RunKernel(2, 256, false, 0, 1.0f, 0.0f, 1); }

TEST_F(SituGluGroupKernelTest, weight_group_fp16) { RunKernel(4, 256, true, 8, 4.0f, 25.0f, 1); }

TEST_F(SituGluGroupKernelTest, activate_right_fp16) { RunKernel(2, 256, true, 0, 1.0f, 0.0f, 0); }

// g >= 97 exercises VFProcessGroupIndexLargeVf (four-unfold int64 reduce).
TEST_F(SituGluGroupKernelTest, group_index_large) { RunKernel(4, 256, false, 97, 1.0f, 0.0f, 1); }
} // namespace
