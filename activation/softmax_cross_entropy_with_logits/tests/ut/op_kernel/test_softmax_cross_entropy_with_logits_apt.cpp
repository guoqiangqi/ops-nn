/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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
#include "../../../op_kernel/arch35/softmax_cross_entropy_with_logits_tiling_data.h"

using namespace std;

extern "C" __global__ __aicore__ void softmax_cross_entropy_with_logits(
    GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backProp, GM_ADDR workspace, GM_ADDR tiling);

class SoftmaxCrossEntropyWithLogitsKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "SoftmaxCrossEntropyWithLogitsKernelTest SetUp" << endl;
    }
    static void TearDownTestCase() {
        cout << "SoftmaxCrossEntropyWithLogitsKernelTest TearDown" << endl;
    }
};

static void RunKernelTest(size_t batchSize, size_t featureSize, uint64_t tilingKey)
{
    size_t featuresSize = batchSize * featureSize * sizeof(float);
    size_t labelsSize = batchSize * featureSize * sizeof(float);
    size_t lossSize = batchSize * sizeof(float);
    size_t backpropSize = batchSize * featureSize * sizeof(float);
    size_t tilingDataSize = sizeof(SoftmaxCrossEntropyWithLogitsTilingData);
    size_t workspaceSize = 32;

    uint8_t* features = (uint8_t*)AscendC::GmAlloc(featuresSize);
    uint8_t* labels = (uint8_t*)AscendC::GmAlloc(labelsSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossSize);
    uint8_t* backprop = (uint8_t*)AscendC::GmAlloc(backpropSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxCrossEntropyWithLogitsTilingData* tilingData = reinterpret_cast<SoftmaxCrossEntropyWithLogitsTilingData*>(tiling);
    tilingData->realCoreNum = 24;
    tilingData->a = batchSize;
    tilingData->r = featureSize;
    tilingData->blockFactor = 2;
    tilingData->tailBlockFactor = 2;
    tilingData->rUbNumFactor = featureSize;
    tilingData->aUbNumFactor = batchSize;
    tilingData->aLoopTimes = 1;
    tilingData->aLoopTimesT = 1;
    tilingData->aLoopTail = 0;
    tilingData->aLoopTailT = 0;
    tilingData->rLoopTime = 1;
    tilingData->rLoopTile = featureSize;
    tilingData->rLoopTileAlign = featureSize;
    tilingData->kTimesTail = 0;
    tilingData->kTimes = 1;
    tilingData->featuresBrcDim = 0;
    tilingData->labelsBrcDim = 0;

    uint32_t blockDim = 24;
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(softmax_cross_entropy_with_logits, blockDim, features, labels, loss, backprop, workspace, tiling);

    AscendC::GmFree(features);
    AscendC::GmFree(labels);
    AscendC::GmFree(loss);
    AscendC::GmFree(backprop);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_softmax_cross_entropy_with_logits_fp32_small)
{
    size_t batchSize = 2;
    size_t featureSize = 4;
    uint64_t tilingKey = 0;  // FullLoad template
    RunKernelTest(batchSize, featureSize, tilingKey);
}

TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_softmax_cross_entropy_with_logits_fp32_medium)
{
    size_t batchSize = 8;
    size_t featureSize = 128;
    uint64_t tilingKey = 0;
    RunKernelTest(batchSize, featureSize, tilingKey);
}

TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_softmax_cross_entropy_with_logits_fp32_large)
{
    size_t batchSize = 16;
    size_t featureSize = 1024;
    uint64_t tilingKey = 0;
    RunKernelTest(batchSize, featureSize, tilingKey);
}

TEST_F(SoftmaxCrossEntropyWithLogitsKernelTest, test_softmax_cross_entropy_with_logits_split_r)
{
    size_t batchSize = 4;
    size_t featureSize = 512;
    uint64_t tilingKey = 1;  // SplitR template
    RunKernelTest(batchSize, featureSize, tilingKey);
}