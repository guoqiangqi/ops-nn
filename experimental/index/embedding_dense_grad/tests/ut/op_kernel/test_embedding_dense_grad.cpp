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
 * \file test_embedding_dense_grad.cpp
 * \brief EmbeddingDenseGrad ascend310p kernel UT（tikicpulib CPU 模型 + 数值断言）。
 *        自分配 GM、自行 memset 0 输出/counts（绕开框架 MemSet），手填 TilingData，
 *        EXPECT_NEAR 全元素对独立 numpy 口径 golden（index_add + 频次缩放 + padding 行清零）。
 */
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <iostream>
#include "gtest/gtest.h"
#include "embedding_dense_grad_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#endif

using namespace std;

// 模板化 kernel 入口：直接 include 实现 .cpp 以拿到 embedding_dense_grad<schMode> 各实例（对齐 add_example UT）。
#include "../../../op_kernel/embedding_dense_grad.cpp"

class embedding_dense_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "embedding_dense_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "embedding_dense_grad_test TearDown\n" << endl; }
};

static inline uint64_t CeilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
static inline uint64_t AlignUp(uint64_t a, uint64_t b) { return CeilDiv(a, b) * b; }

// 确定性 grad 值（同一公式同时喂 kernel 与 golden）。
static inline float GradVal(int r, int d)
{
    int k = (r * 31 + d * 7) % 97;
    return 0.01f * static_cast<float>(k - 48);
}

// numpy 口径 golden：对全部行做 index_add，可选频次缩放，最后清零 padding 行。
static void ComputeGolden(
    const std::vector<float>& grad, const std::vector<int32_t>& idx, int N, int D, int numWeights, int64_t paddingIdx,
    bool scale, std::vector<double>& yref)
{
    yref.assign(static_cast<size_t>(numWeights) * D, 0.0);
    std::vector<long> counts(numWeights, 0);
    for (int r = 0; r < N; ++r) {
        int id = idx[r];
        if (id < 0 || id >= numWeights) {
            continue;
        }
        counts[id] += 1;
        for (int d = 0; d < D; ++d) {
            yref[static_cast<size_t>(id) * D + d] += static_cast<double>(grad[static_cast<size_t>(r) * D + d]);
        }
    }
    if (scale) {
        for (int w = 0; w < numWeights; ++w) {
            if (counts[w] > 1) {
                for (int d = 0; d < D; ++d) {
                    yref[static_cast<size_t>(w) * D + d] /= static_cast<double>(counts[w]);
                }
            }
        }
    }
    if (paddingIdx >= 0 && paddingIdx < numWeights) {
        for (int d = 0; d < D; ++d) {
            yref[static_cast<size_t>(paddingIdx) * D + d] = 0.0;
        }
    }
}

// 按 host tiling 公式手算 TilingData（D 非对齐/空 indices/scale 强制单核标量 fallback）。
static void FillTiling(
    EmbeddingDenseGradTilingData* t, int N, int D, int numWeights, int64_t paddingIdx, bool scale, uint64_t coreNum)
{
    memset(t, 0, sizeof(*t));
    t->gradRow = static_cast<uint64_t>(N);
    t->numWeights = static_cast<uint64_t>(numWeights);
    t->embeddingDim = static_cast<uint64_t>(D);
    t->paddingIdx = paddingIdx;
    t->scaleGradByFreq = scale ? 1 : 0;
    t->tailDim = static_cast<uint64_t>(D) % 8;
    t->alignedDim = static_cast<uint64_t>(D) - t->tailDim;
    t->idxPerLoop = 2048;

    uint64_t cn = coreNum;
    if (t->tailDim != 0 || N == 0 || scale) {
        cn = 1;
        t->formerRowNum = static_cast<uint64_t>(N);
        t->tailRowNum = static_cast<uint64_t>(N);
        t->formerRowRepTime = 0;
    } else {
        t->formerRowNum = static_cast<uint64_t>(N) / cn + 1;
        t->tailRowNum = static_cast<uint64_t>(N) / cn;
        t->formerRowRepTime = static_cast<uint64_t>(N) % cn;
    }
    const uint64_t maxChunk = 4096;
    t->formerEmbeddingDim = (static_cast<uint64_t>(D) < maxChunk) ? static_cast<uint64_t>(D) : maxChunk;
    t->formerDimRepTime = static_cast<uint64_t>(D) / t->formerEmbeddingDim;
    t->tailEmbeddingDim = static_cast<uint64_t>(D) % t->formerEmbeddingDim;
    t->rowsPerLoop = 1;
    t->usedCoreNum = cn;

    const uint64_t per = CeilDiv(t->numWeights, cn);
    t->scaleWeightPerCore = AlignUp(per, 8);
    t->countWsLen = scale ? (CeilDiv(t->numWeights, 8) + 1) * 8 * sizeof(float) : 0;
    t->syncWsLen = scale ? cn * 32 : 0;
}

// 按 tilingKey 设置 kernel 模式并实例化对应模板 kernel 后启动（从 RunCase 抽出，降复杂度）。
static void LaunchEdgKernel(
    int tilingKey, uint32_t blockNum, uint8_t* grad, uint8_t* sidx, uint8_t* out, uint8_t* ws, uint8_t* tiling)
{
#if (__CCE_AICORE__ == 200)
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
#else
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
#endif
    ICPU_SET_TILING_KEY(tilingKey);
    // 按 tilingKey 实例化对应的模板 kernel（非捕获 lambda 包，对齐 add_example UT）。
    if (tilingKey == EDG_SCH_MODE_SCALE) {
        auto kfunc = [](GM_ADDR g, GM_ADDR s, GM_ADDR o, GM_ADDR w, GM_ADDR t) {
            ::embedding_dense_grad<EDG_SCH_MODE_SCALE>(g, s, o, w, t);
        };
        ICPU_RUN_KF(kfunc, blockNum, grad, sidx, out, ws, tiling);
    } else if (tilingKey == EDG_SCH_MODE_UNIQUE) {
        auto kfunc = [](GM_ADDR g, GM_ADDR s, GM_ADDR o, GM_ADDR w, GM_ADDR t) {
            ::embedding_dense_grad<EDG_SCH_MODE_UNIQUE>(g, s, o, w, t);
        };
        ICPU_RUN_KF(kfunc, blockNum, grad, sidx, out, ws, tiling);
    } else {
        auto kfunc = [](GM_ADDR g, GM_ADDR s, GM_ADDR o, GM_ADDR w, GM_ADDR t) {
            ::embedding_dense_grad<EDG_SCH_MODE_DEFAULT>(g, s, o, w, t);
        };
        ICPU_RUN_KF(kfunc, blockNum, grad, sidx, out, ws, tiling);
    }
}

static void RunCase(
    const std::vector<int32_t>& idxIn, int D, int numWeights, int64_t paddingIdx, bool scale, uint64_t coreNum,
    uint32_t blockNum, int tilingKey, double tol = 1e-4)
{
    const int N = static_cast<int>(idxIn.size());

    std::vector<float> gradH(static_cast<size_t>(N) * D);
    for (int r = 0; r < N; ++r) {
        for (int d = 0; d < D; ++d) {
            gradH[static_cast<size_t>(r) * D + d] = GradVal(r, d);
        }
    }
    std::vector<double> yref;
    ComputeGolden(gradH, idxIn, N, D, numWeights, paddingIdx, scale, yref);

    const size_t idxAllocN = static_cast<size_t>(AlignUp(static_cast<uint64_t>(N), 8)); // 对齐主路径 DataCopy 整 32B
    const size_t gradBytes = static_cast<size_t>(AlignUp(static_cast<uint64_t>(N) * D * sizeof(float), 32));
    const size_t idxBytes = static_cast<size_t>(AlignUp(idxAllocN * sizeof(int32_t), 32));
    const size_t yBytes = static_cast<size_t>(AlignUp(static_cast<uint64_t>(numWeights) * D * sizeof(float), 32));
    const size_t wsBytes = 16 * 1024 * 1024;
    const size_t tilingBytes = sizeof(EmbeddingDenseGradTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradBytes);
    uint8_t* sidx = (uint8_t*)AscendC::GmAlloc(idxBytes);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(yBytes);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(wsBytes);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingBytes);

    memset(grad, 0, gradBytes);
    memcpy(grad, gradH.data(), static_cast<size_t>(N) * D * sizeof(float));
    memset(sidx, 0, idxBytes);
    memcpy(sidx, idxIn.data(), static_cast<size_t>(N) * sizeof(int32_t));
    memset(out, 0, yBytes); // 自清零输出，替代框架 MemSet
    memset(ws, 0, wsBytes); // counts/同步区起始 0

    FillTiling(reinterpret_cast<EmbeddingDenseGradTilingData*>(tiling), N, D, numWeights, paddingIdx, scale, coreNum);

    LaunchEdgKernel(tilingKey, blockNum, grad, sidx, out, ws, tiling);

    const float* outData = reinterpret_cast<const float*>(out);
    for (int w = 0; w < numWeights; ++w) {
        for (int d = 0; d < D; ++d) {
            const double e = yref[static_cast<size_t>(w) * D + d];
            EXPECT_NEAR(static_cast<double>(outData[static_cast<size_t>(w) * D + d]), e, tol * (1.0 + std::fabs(e)))
                << "mismatch at w=" << w << " d=" << d;
        }
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(sidx);
    AscendC::GmFree(out);
    AscendC::GmFree(ws);
    AscendC::GmFree(tiling);
}

// key0 默认：grad[8,16]，idx=[0,0,1,1,1,3,5,5]，nW=6，padding=1（行1清零）。
TEST_F(embedding_dense_grad_test, key0_base_N8_D16_pad1)
{
    RunCase({0, 0, 1, 1, 1, 3, 5, 5}, 16, 6, 1, false, 2, 2, 0);
}

// key0 D 非对齐 fallback：D=10 走单核标量路径。
TEST_F(embedding_dense_grad_test, key0_D10_fallback_pad1)
{
    RunCase({0, 0, 1, 1, 1, 3, 5, 5}, 10, 6, 1, false, 2, 2, 0);
}

// key0 单行 N=1（core1 配 0 行）。
TEST_F(embedding_dense_grad_test, key0_single_N1) { RunCase({0}, 16, 4, -1, false, 2, 2, 0); }

// key0 全同 idx 长段 N=160：跨核原子加覆盖长段累加路径。
TEST_F(embedding_dense_grad_test, key0_allsame_flush_N160)
{
    std::vector<int32_t> idx(160, 2);
    RunCase(idx, 16, 4, -1, false, 2, 2, 0, 2e-4);
}

// key1 scale + padding：idx=[0,0,1,1,1,3,5,5]，nW=6，padding=1，频次缩放。
TEST_F(embedding_dense_grad_test, key1_scale_pad1_N8_D16)
{
    RunCase({0, 0, 1, 1, 1, 3, 5, 5}, 16, 6, 1, true, 2, 2, 1);
}

// key1 scale 无 padding：覆盖 count=3(/3) 与 count=2(/2) 的频次缩放。
TEST_F(embedding_dense_grad_test, key1_scale_nopad_N6_D16) { RunCase({0, 0, 0, 2, 2, 5}, 16, 6, -1, true, 2, 2, 1); }
