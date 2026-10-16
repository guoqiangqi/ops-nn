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
 * \file test_mlp_matmul_splitk.cpp
 * \brief MlpMatmulSplitk kernel UT（x86 CPU 仿真，output = input @ weight，K 轴切分）
 *
 * 直接复用生产入口 mlp_matmul_splitk（包含生产 kernel 实现），单核单 K 分块执行。
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../../op_kernel/mlp_matmul_splitk.cpp"

namespace {

constexpr size_t SYS_WORKSPACE = 16UL * 1024UL * 1024UL;

void FillCubeTiling(TCubeTiling& tiling, uint32_t m, uint32_t n, uint32_t k)
{
    auto alignUp16 = [](uint32_t value) { return (value + 15U) / 16U * 16U; };
    memset(&tiling, 0, sizeof(TCubeTiling));
    tiling.usedCoreNum = 1;
    tiling.M = static_cast<int32_t>(m);
    tiling.N = static_cast<int32_t>(n);
    tiling.Ka = static_cast<int32_t>(k);
    tiling.Kb = static_cast<int32_t>(k);
    tiling.singleCoreM = static_cast<int32_t>(m);
    tiling.singleCoreN = static_cast<int32_t>(n);
    tiling.singleCoreK = static_cast<int32_t>(k);
    tiling.baseM = static_cast<int32_t>(alignUp16(m));
    tiling.baseN = static_cast<int32_t>(alignUp16(n));
    tiling.baseK = static_cast<int32_t>(alignUp16(k));
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 0;
    tiling.iterateOrder = 0;
    tiling.shareMode = 0;
    tiling.shareL1Size = 262144;
    tiling.shareL0CSize = 131072;
    tiling.shareUbSize = 0;
    tiling.batchM = 1;
    tiling.batchN = 1;
    tiling.singleBatchM = 1;
    tiling.singleBatchN = 1;
    tiling.dbL0A = 2;
    tiling.dbL0B = 2;
    tiling.dbL0C = 1;
    tiling.BatchNum = 0;
}

struct SplitkParam {
    uint64_t tilingKey;
    bool transA;
    bool transB;
    uint32_t m;
    uint32_t n;
    uint32_t k;
};

void RunCase(const SplitkParam& param)
{
    const uint32_t m = param.m;
    const uint32_t n = param.n;
    const uint32_t k = param.k;
    const size_t inputElems = static_cast<size_t>(m) * k;
    const size_t weightElems = static_cast<size_t>(k) * n;
    const size_t outputElems = static_cast<size_t>(m) * n;

    uint8_t* inputGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputElems * sizeof(float)));
    uint8_t* weightGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(weightElems * sizeof(float)));
    uint8_t* outputGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputElems * sizeof(float)));
    uint8_t* workspaceGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(SYS_WORKSPACE));
    uint8_t* tilingGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(MlpMatmulSplitkTilingData)));

    std::vector<float> input(inputElems);
    std::vector<float> weight(weightElems);
    for (size_t i = 0; i < inputElems; ++i) {
        input[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
    }
    for (size_t i = 0; i < weightElems; ++i) {
        weight[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    }
    memcpy(inputGm, input.data(), inputElems * sizeof(float));
    memcpy(weightGm, weight.data(), weightElems * sizeof(float));
    memset(outputGm, 0, outputElems * sizeof(float));

    MlpMatmulSplitkTilingData tiling;
    memset(&tiling, 0, sizeof(tiling));
    tiling.blockM = m;
    tiling.blockN = n;
    tiling.blockK = k;
    FillCubeTiling(tiling.cubeTilingData, m, n, k);
    memcpy(tilingGm, &tiling, sizeof(tiling));

    ICPU_SET_TILING_KEY(param.tilingKey);
    ICPU_RUN_KF(mlp_matmul_splitk, 1, inputGm, weightGm, outputGm, workspaceGm, tilingGm);

    std::vector<float> got(outputElems);
    memcpy(got.data(), outputGm, outputElems * sizeof(float));
    const float atol = 1.0e-3f;
    const float rtol = 1.0e-3f;
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                float lhs = param.transA ? input[static_cast<size_t>(kk) * m + i] :
                                           input[static_cast<size_t>(i) * k + kk];
                float rhs = param.transB ? weight[static_cast<size_t>(j) * k + kk] :
                                           weight[static_cast<size_t>(kk) * n + j];
                acc += lhs * rhs;
            }
            size_t idx = static_cast<size_t>(i) * n + j;
            float tol = atol + rtol * std::fabs(acc);
            EXPECT_LE(std::fabs(got[idx] - acc), tol) << "index " << idx << " got " << got[idx] << " expect " << acc;
        }
    }

    AscendC::GmFree(inputGm);
    AscendC::GmFree(weightGm);
    AscendC::GmFree(outputGm);
    AscendC::GmFree(workspaceGm);
    AscendC::GmFree(tilingGm);
}

class MlpMatmulSplitkKernelTest : public testing::Test {};

TEST_F(MlpMatmulSplitkKernelTest, Fp32NN) { RunCase({0, false, false, 16, 64, 64}); }
TEST_F(MlpMatmulSplitkKernelTest, Fp32NT) { RunCase({1, false, true, 16, 64, 64}); }
TEST_F(MlpMatmulSplitkKernelTest, Fp32TN) { RunCase({2, true, false, 16, 64, 64}); }
TEST_F(MlpMatmulSplitkKernelTest, Fp32TT) { RunCase({3, true, true, 16, 64, 64}); }

} // namespace
