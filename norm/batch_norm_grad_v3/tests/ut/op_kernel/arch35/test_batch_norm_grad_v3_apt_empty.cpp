/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_batch_norm_grad_v3_apt_empty.cpp
 * \brief BatchNormGradV3 空进空模板(950 apt 入口, tilingKey 60000000)kernel UT
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../batch_norm_grad_v3_tiling_def.h"

// v3 kernel 使用未限定的 Reg 接口名(LoadAlign 等), 本机 CANN 将其置于 AscendC::Reg 下
using namespace AscendC::Reg;

#include "batch_norm_grad_v3_apt.cpp"

namespace {
struct GmDeleter {
    void operator()(uint8_t* pointer) const { AscendC::GmFree(pointer); }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;
GmBuffer AllocateGm(size_t bytes) { return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc((bytes + 31) / 32 * 32))); }
} // namespace

// 空进非空出: dy 的 N 维为 0、C > 0, 空模板向 (C,) 的 dweight/dbias duplicate 0;
// dx 为空不写; 越界守卫字节不应被改写(数值验证见 EMPTY_KERNEL_WRITE_VERIFY 说明)
TEST(batch_norm_grad_v3_empty_test, empty_input_n_zero)
{
    constexpr int64_t cLen = 64;
    constexpr size_t guardElems = 8;
    constexpr float sentinel = 12345.0f;
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t gradBytes = (cLen + 2 * guardElems) * sizeof(float);

    auto dy = AllocateGm(32);
    auto x = AllocateGm(32);
    auto weight = AllocateGm(32);
    auto runningMean = AllocateGm(32);
    auto runningVar = AllocateGm(32);
    auto saveMean = AllocateGm(32);
    auto saveRstd = AllocateGm(32);
    auto dx = AllocateGm(32);
    auto dweight = AllocateGm(gradBytes);
    auto dbias = AllocateGm(gradBytes);
    auto workspace = AllocateGm(32);
    auto tiling = AllocateGm(sizeof(BatchNormGradV3EmptyTilingData));
    ASSERT_NE(dweight.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    auto initEmpty = [&](GmBuffer& buf) { memset(buf.get(), emptySentinel, 32); };
    initEmpty(dy);
    initEmpty(x);
    initEmpty(weight);
    initEmpty(runningMean);
    initEmpty(runningVar);
    initEmpty(saveMean);
    initEmpty(saveRstd);
    initEmpty(dx);
    auto initGrad = [&](GmBuffer& buf) {
        std::fill_n(reinterpret_cast<float*>(buf.get()), cLen + 2 * guardElems, sentinel);
    };
    initGrad(dweight);
    initGrad(dbias);

    auto* td = reinterpret_cast<BatchNormGradV3EmptyTilingData*>(tiling.get());
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerCore = cLen;
    td->rowsPerTailCore = cLen;
    td->tailCoreStartIndex = 0;
    td->rowsPerLoop = cLen;

    // kernel 的 [0, cLen) 对应输出区 [guardElems, guardElems + cLen)
    auto offset = [&](GmBuffer& buf) { return buf.get() + guardElems * sizeof(float); };
    ICPU_SET_TILING_KEY(60000000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_grad_v3, 1, dy.get(), x.get(), weight.get(), runningMean.get(), runningVar.get(),
                saveMean.get(), saveRstd.get(), dx.get(), offset(dweight), offset(dbias), workspace.get(),
                tiling.get());

    auto checkGrad = [&](GmBuffer& buf, const char* name) {
        const float* out = reinterpret_cast<const float*>(buf.get());
#ifdef EMPTY_KERNEL_WRITE_VERIFY
        for (int64_t i = 0; i < cLen; i++) {
            ASSERT_EQ(out[guardElems + i], 0.0f) << name << " elem=" << i;
        }
#endif
        for (size_t i = 0; i < guardElems; i++) {
            EXPECT_EQ(out[i], sentinel) << name << " prefix guard=" << i;
            EXPECT_EQ(out[guardElems + cLen + i], sentinel) << name << " suffix guard=" << i;
        }
    };
    checkGrad(dweight, "dweight");
    checkGrad(dbias, "dbias");
    for (size_t i = 0; i < 32; i++) {
        EXPECT_EQ(dx.get()[i], emptySentinel) << "dx byte=" << i;
    }
}

// 空进空出: C = 0, 所有输出为空, kernel 不写任何数据, 不应崩溃
TEST(batch_norm_grad_v3_empty_test, empty_channel_zero)
{
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t kTensorCount = 13; // 11 个 tensor + workspace 占位 + tiling
    constexpr size_t kSlotBytes = 64;
    // 单块分配后切分指针(参照 add_rms_norm_cast 用例), 规避组合二进制下多次 GmAlloc 踩坏内存
    auto block = AllocateGm(kTensorCount * kSlotBytes);
    ASSERT_NE(block.get(), nullptr);
    memset(block.get(), emptySentinel, kTensorCount * kSlotBytes);
    uint8_t* bufs[kTensorCount] = {nullptr};
    const char* names[kTensorCount] = {"dy", "x", "weight", "running_mean", "running_var", "save_mean", "save_rstd",
                                       "dx", "dweight", "dbias", "workspace", "tiling"};
    for (size_t b = 0; b < kTensorCount; b++) {
        bufs[b] = block.get() + b * kSlotBytes;
    }
    auto* td = reinterpret_cast<BatchNormGradV3EmptyTilingData*>(bufs[12]);
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerLoop = 1; // C == 0 时 tiling 保底值

    ICPU_SET_TILING_KEY(60000000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_grad_v3, 1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
                bufs[8], bufs[9], bufs[10], bufs[11]);

    for (size_t b = 0; b < 11; b++) {
        for (size_t i = 0; i < 32; i++) {
            EXPECT_EQ(bufs[b][i], emptySentinel) << names[b] << " byte=" << i;
        }
    }
}
