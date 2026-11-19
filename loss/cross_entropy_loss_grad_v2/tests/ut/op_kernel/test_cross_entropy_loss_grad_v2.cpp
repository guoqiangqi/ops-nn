/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <cstring>
#include <memory>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_tiling_data.h"
#include "../../../op_kernel/arch35/cross_entropy_loss_grad_v2.cpp"

TEST(CrossEntropyLossGradV2KernelTest, SuppliedLseAndExactInplaceAlias)
{
    using Buffer = std::unique_ptr<uint8_t, void (*)(void*)>;
    auto allocate = [](size_t bytes) {
        return Buffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes)), [](void* ptr) { AscendC::GmFree(ptr); });
    };
    auto x = allocate(32);
    auto target = allocate(32);
    auto upstream = allocate(32);
    auto lse = allocate(32);
    auto tiling = allocate(sizeof(CrossEntropyLossRegBaseTilingData));
    std::memset(x.get(), 0, 32);
    reinterpret_cast<int64_t*>(target.get())[0] = 1;
    reinterpret_cast<float*>(upstream.get())[0] = 0.5f;
    reinterpret_cast<float*>(lse.get())[0] = std::log(7.0f) + 1.0f;
    auto* t = reinterpret_cast<CrossEntropyLossRegBaseTilingData*>(tiling.get());
    *t = {};
    t->realCoreNum = t->frontCoreNSize = 1;
    t->C = 7;
    t->cOnceNum = 128;
    t->ignoreIndex = -100;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    auto kernel = cross_entropy_loss_grad_v2<0>;
    ICPU_RUN_KF(kernel, 1, x.get(), target.get(), upstream.get(), lse.get(), x.get(), nullptr, tiling.get());
    for (int i = 0; i < 7; ++i) {
        const float expected = (std::exp(-std::log(7.0f) - 1.0f) - (i == 1 ? 1.0f : 0.0f)) * 0.5f;
        EXPECT_NEAR(reinterpret_cast<float*>(x.get())[i], expected, 1e-5f);
    }
}
