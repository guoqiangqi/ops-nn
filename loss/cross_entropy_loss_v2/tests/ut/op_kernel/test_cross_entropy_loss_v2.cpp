/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/cross_entropy_loss_v2.cpp"
template <uint64_t Schedule>
__global__ __aicore__ void legacy_reference(GM_ADDR x, GM_ADDR target, GM_ADDR loss, GM_ADDR logProb, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(CrossEntropyLossRegBaseTilingData, t, tiling);
    AscendC::TPipe pipe;
    if constexpr (Schedule == 0) {
        CrossEntropyLoss::CrossEntropyLossBigC<float, int64_t, 0, 0, 0, 0> old;
        old.Init(x, target, nullptr, loss, logProb, nullptr, nullptr, nullptr, &t, &pipe);
        old.Process();
    } else {
        CrossEntropyLoss::CrossEntropyLossFullLoad<float, int64_t, 0, 0, 0, 0> old;
        old.Init(x, target, nullptr, loss, logProb, nullptr, nullptr, nullptr, &t, &pipe);
        old.Process();
    }
}
namespace {
using Buffer = std::unique_ptr<uint8_t, void (*)(void*)>;
Buffer Alloc(size_t n)
{
    return {reinterpret_cast<uint8_t*>(AscendC::GmAlloc(n)), [](void* p) { AscendC::GmFree(p); }};
}
template <uint64_t Schedule>
void Check()
{
    auto x = Alloc(32 * sizeof(float)), target = Alloc(32), loss = Alloc(32), lse = Alloc(32);
    auto legacyLoss = Alloc(32), logProb = Alloc(32 * sizeof(float));
    auto tiling = Alloc(sizeof(CrossEntropyLossRegBaseTilingData));
    std::fill_n(reinterpret_cast<float*>(x.get()), 32, 0.0f);
    reinterpret_cast<int64_t*>(target.get())[0] = 1;
    reinterpret_cast<int64_t*>(target.get())[1] = 3;
    auto* t = reinterpret_cast<CrossEntropyLossRegBaseTilingData*>(tiling.get());
    *t = {};
    t->realCoreNum = 1;
    t->frontCoreNSize = 2;
    t->C = 7;
    t->ignoreIndex = -100;
    t->labelSmooth1 = 1.0f;
    t->onceNSize = t->onceNSizeT = 2;
    t->cOnceNum = 128;
    t->db = 1;
    if constexpr (Schedule == 0) {
        t->nLoopTimesB = t->nLoopTimesT = 1;
        t->cLoopTimes = t->kTimes = 1;
        t->cOnceNumTail = 7;
    } else {
        t->cOnceNum = 8;
        t->nTailNumB = t->nTailNumT = 2;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(Schedule);
    auto kernel = cross_entropy_loss_v2<Schedule>;
    ICPU_RUN_KF(kernel, 1, x.get(), target.get(), loss.get(), lse.get(), nullptr, tiling.get());
    // Run the unchanged original class on identical data and tiling.
    auto oldKernel = legacy_reference<Schedule>;
    ICPU_RUN_KF(oldKernel, 1, x.get(), target.get(), legacyLoss.get(), logProb.get(), tiling.get());
    EXPECT_EQ(std::memcmp(loss.get(), legacyLoss.get(), 2 * sizeof(float)), 0);
    EXPECT_NEAR(reinterpret_cast<float*>(loss.get())[0], std::log(7.0f), 1e-5f);
    EXPECT_NEAR(reinterpret_cast<float*>(lse.get())[0], std::log(7.0f), 1e-5f);
}
} // namespace
TEST(CrossEntropyLossV2Kernel, MatchesOriginalFullAndBigC)
{
    Check<0>();
    Check<2>();
}
