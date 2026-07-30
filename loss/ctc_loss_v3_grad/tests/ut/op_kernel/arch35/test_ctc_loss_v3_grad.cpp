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
 * \file test_ctc_loss_v3_grad.cpp
 * \brief CTCLossV3Grad arch35 kernel UT.
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "tikicpulib.h"

#ifndef DTYPE_GRAD
#define DTYPE_GRAD float
#endif

#ifndef DTYPE_TARGETS
#define DTYPE_TARGETS int64_t
#endif

#include "ctc_loss_v3_grad_arch35_tiling_def.h"
#include "arch35/ctc_loss_v3_grad.cpp"

namespace {
constexpr uint64_t WORKSPACE_SIZE = 16ULL * 1024ULL * 1024ULL;
constexpr int64_t SIMT_THREAD_ALIGN = 32;

int64_t AlignSimtThreadNum(const int64_t threadNum)
{
    if (threadNum <= 0) {
        return 0;
    }
    return ((threadNum + SIMT_THREAD_ALIGN - 1) / SIMT_THREAD_ALIGN) * SIMT_THREAD_ALIGN;
}

void FillTiling(CTCLossV3GradTilingData4AscendC& tilingData)
{
    constexpr int64_t batchSize = 1;
    constexpr int64_t maxInputLength = 2;
    constexpr int64_t symbolSet = 3;
    constexpr int64_t alphaLength = 3;
    constexpr int64_t gradElems = batchSize * maxInputLength * symbolSet;
    constexpr int64_t alphaElems = batchSize * maxInputLength * alphaLength;

    tilingData.alphaLength = alphaLength;
    tilingData.maxInputLength = maxInputLength;
    tilingData.symbolSet = symbolSet;
    tilingData.batchSize = batchSize;
    tilingData.targetsDimNum = 2;
    tilingData.sDimRange = 1;
    tilingData.targetsNum = 1;
    tilingData.BLANK = 0;
    tilingData.zeroInfinity = 0;
    tilingData.blockDimX = AlignSimtThreadNum(alphaLength);
    tilingData.blockDimY = 1;
    tilingData.logAlphaT = maxInputLength;
    tilingData.logBetaThreadNum = tilingData.blockDimX * tilingData.blockDimY;
    tilingData.updateLcabThreadNum = AlignSimtThreadNum(maxInputLength);
    tilingData.calGradThreadNum = AlignSimtThreadNum(gradElems);
    tilingData.initGradGmStartBlock = 0;
    tilingData.initGradGmEndBlock = 0;
    tilingData.initGradGmSizePerBlock = gradElems;
    tilingData.initGradGmSizeLastBlock = gradElems;
    tilingData.initLogBetaGmStartBlock = 1;
    tilingData.initLogBetaGmEndBlock = 1;
    tilingData.initLogBetaGmSizePerBlock = alphaElems;
    tilingData.initLogBetaGmSizeLastBlock = alphaElems;
    tilingData.initTempGradGmStartBlock = 2;
    tilingData.initTempGradGmEndBlock = 2;
    tilingData.initTempGradGmSizePerBlock = gradElems;
    tilingData.initTempGradGmSizeEndBlock = gradElems;
}
} // namespace

class CTCLossV3GradArch35Kernel : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CTCLossV3GradArch35Kernel SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CTCLossV3GradArch35Kernel TearDown" << std::endl; }
};

TEST_F(CTCLossV3GradArch35Kernel, ctc_loss_v3_grad_fp32_int64_smoke)
{
    constexpr int64_t batchSize = 1;
    constexpr int64_t maxInputLength = 2;
    constexpr int64_t symbolSet = 3;
    constexpr int64_t alphaLength = 3;
    constexpr int64_t gradElems = batchSize * maxInputLength * symbolSet;
    constexpr int64_t alphaElems = batchSize * maxInputLength * alphaLength;

    std::vector<float> gradOut = {1.0f};
    std::vector<float> logProbs(gradElems, -1.0f);
    std::vector<int64_t> targets = {1};
    std::vector<int64_t> inputLengths = {2};
    std::vector<int64_t> targetLengths = {1};
    std::vector<float> negLogLikelihood = {2.0f};
    std::vector<float> logAlpha(alphaElems, 0.0f);
    std::vector<float> grad(gradElems, 0.0f);

    auto* gradOutGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(gradOut.size() * sizeof(float)));
    auto* logProbsGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(logProbs.size() * sizeof(float)));
    auto* targetsGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(targets.size() * sizeof(int64_t)));
    auto* inputLengthsGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputLengths.size() * sizeof(int64_t)));
    auto* targetLengthsGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(targetLengths.size() * sizeof(int64_t)));
    auto* negLogLikelihoodGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(negLogLikelihood.size() * sizeof(float)));
    auto* logAlphaGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(logAlpha.size() * sizeof(float)));
    auto* gradGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(grad.size() * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CTCLossV3GradTilingData4AscendC)));

    std::memcpy(gradOutGm, gradOut.data(), gradOut.size() * sizeof(float));
    std::memcpy(logProbsGm, logProbs.data(), logProbs.size() * sizeof(float));
    std::memcpy(targetsGm, targets.data(), targets.size() * sizeof(int64_t));
    std::memcpy(inputLengthsGm, inputLengths.data(), inputLengths.size() * sizeof(int64_t));
    std::memcpy(targetLengthsGm, targetLengths.data(), targetLengths.size() * sizeof(int64_t));
    std::memcpy(negLogLikelihoodGm, negLogLikelihood.data(), negLogLikelihood.size() * sizeof(float));
    std::memcpy(logAlphaGm, logAlpha.data(), logAlpha.size() * sizeof(float));
    std::memset(gradGm, 0, grad.size() * sizeof(float));
    std::memset(workspace, 0, WORKSPACE_SIZE);

    auto* tilingData = reinterpret_cast<CTCLossV3GradTilingData4AscendC*>(tiling);
    FillTiling(*tilingData);

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint32_t numBlocks = static_cast<uint32_t>(tilingData->logBetaThreadNum);
    ICPU_RUN_KF(ctc_loss_v3_grad, numBlocks, gradOutGm, logProbsGm, targetsGm, inputLengthsGm, targetLengthsGm,
                negLogLikelihoodGm, logAlphaGm, gradGm, workspace, tiling);

    std::memcpy(grad.data(), gradGm, grad.size() * sizeof(float));
    for (float value : grad) {
        EXPECT_TRUE(std::isfinite(value));
    }

    AscendC::GmFree(gradOutGm);
    AscendC::GmFree(logProbsGm);
    AscendC::GmFree(targetsGm);
    AscendC::GmFree(inputLengthsGm);
    AscendC::GmFree(targetLengthsGm);
    AscendC::GmFree(negLogLikelihoodGm);
    AscendC::GmFree(logAlphaGm);
    AscendC::GmFree(gradGm);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
