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
 * \file test_cosine_embedding_loss.cpp
 * \brief CosineEmbeddingLoss arch35 kernel UT.
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "../cosine_embedding_loss_tiling_def.h"
#include "cosine_embedding_loss.cpp"

namespace {
constexpr uint64_t WORKSPACE_SIZE = 32ULL * 1024ULL * 1024ULL;

void FillCosineTiling(CosineEmbeddingLossTilingData& tilingData, int64_t n, int64_t d, uint32_t reduction,
                      float margin)
{
    tilingData.n = n;
    tilingData.d = d;
    tilingData.dAlign = ((d + 15) / 16) * 16;
    tilingData.rowsPerCore = n;
    tilingData.tailRows = n;
    tilingData.usedCoreNum = 1;
    tilingData.ubTileRows = n;
    tilingData.reduceTmpBytes = 4096;
    tilingData.reduction = reduction;
    tilingData.dtypeKey = 0;
    tilingData.margin = margin;
    tilingData.meanCoef = (reduction == 2) ? (1.0f / static_cast<float>(n)) : 1.0f;
    tilingData.eps = 1e-12f;
}

void RunCosineKernel(const std::vector<float>& x1Host, const std::vector<float>& x2Host,
                     const std::vector<float>& targetHost, int64_t n, int64_t d, uint32_t reduction, float margin,
                     std::vector<float>& yHost)
{
    const size_t matrixBytes = x1Host.size() * sizeof(float);
    const size_t targetBytes = targetHost.size() * sizeof(float);
    const size_t outputBytes = yHost.size() * sizeof(float);
    const size_t tilingBytes = sizeof(CosineEmbeddingLossTilingData);

    auto* x1 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(matrixBytes));
    auto* x2 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(matrixBytes));
    auto* target = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(targetBytes));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputBytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));

    std::memcpy(x1, x1Host.data(), matrixBytes);
    std::memcpy(x2, x2Host.data(), matrixBytes);
    std::memcpy(target, targetHost.data(), targetBytes);
    std::memset(y, 0, outputBytes);
    std::memset(workspace, 0, WORKSPACE_SIZE);

    auto* tilingData = reinterpret_cast<CosineEmbeddingLossTilingData*>(tiling);
    FillCosineTiling(*tilingData, n, d, reduction, margin);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(cosine_embedding_loss, 1, x1, x2, target, y, workspace, tiling);

    std::memcpy(yHost.data(), y, outputBytes);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(target);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

class CosineEmbeddingLossArch35Kernel : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CosineEmbeddingLossArch35Kernel SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CosineEmbeddingLossArch35Kernel TearDown" << std::endl; }
};

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_two_rows)
{
    std::vector<float> x1 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> x2 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(2, 0.0f);

    RunCosineKernel(x1, x2, target, 2, 3, 0, 0.2f, y);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.8f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, mean_fp32_two_rows)
{
    std::vector<float> x1 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> x2 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, 2, 3, 2, 0.2f, y);

    EXPECT_NEAR(y[0], 0.4f, 1e-4f);
}
