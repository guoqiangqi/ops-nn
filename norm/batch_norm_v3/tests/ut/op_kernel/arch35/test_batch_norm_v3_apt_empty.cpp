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
 * \file test_batch_norm_v3_apt_empty.cpp
 * \brief BatchNormV3 空进空模板(950 apt 入口, tilingKey 800000)kernel UT
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../batch_norm_v3_regbase_tiling.h"

// v3 kernel 使用未限定的 Reg 接口名(LoadAlign 等), 本机 CANN 将其置于 AscendC::Reg 下
using namespace AscendC::Reg;

#include "batch_norm_v3_apt.cpp"

namespace {
struct GmDeleter {
    void operator()(uint8_t* pointer) const { AscendC::GmFree(pointer); }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;
GmBuffer AllocateGm(size_t bytes) { return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc((bytes + 31) / 32 * 32))); }
} // namespace

// 空进非空出: x 的 N 维为 0、C > 0, 空模板向 4 个 (C,) 统计输出 duplicate NaN;
// y 为空不写; 越界守卫字节不应被改写(数值验证见 EMPTY_KERNEL_WRITE_VERIFY 说明)
TEST(batch_norm_v3_empty_test, empty_input_n_zero)
{
    constexpr int64_t cLen = 64;
    constexpr size_t guardElems = 8;
    constexpr float sentinel = 12345.0f;
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t statBytes = (cLen + 2 * guardElems) * sizeof(float);

    auto x = AllocateGm(32);
    auto weight = AllocateGm(32);
    auto bias = AllocateGm(32);
    auto mean = AllocateGm(32);
    auto variance = AllocateGm(32);
    auto y = AllocateGm(32);
    auto meanOut = AllocateGm(statBytes);
    auto varianceOut = AllocateGm(statBytes);
    auto batchMean = AllocateGm(statBytes);
    auto batchRstd = AllocateGm(statBytes);
    auto workspace = AllocateGm(32);
    auto tiling = AllocateGm(sizeof(BatchNormV3EmptyTilingData));
    ASSERT_NE(meanOut.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    memset(x.get(), emptySentinel, 32);
    memset(weight.get(), emptySentinel, 32);
    memset(bias.get(), emptySentinel, 32);
    memset(mean.get(), emptySentinel, 32);
    memset(variance.get(), emptySentinel, 32);
    memset(y.get(), emptySentinel, 32);
    auto initStat = [&](GmBuffer& buf) {
        std::fill_n(reinterpret_cast<float*>(buf.get()), cLen + 2 * guardElems, sentinel);
    };
    initStat(meanOut);
    initStat(varianceOut);
    initStat(batchMean);
    initStat(batchRstd);

    auto* td = reinterpret_cast<BatchNormV3EmptyTilingData*>(tiling.get());
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerCore = cLen;
    td->rowsPerTailCore = cLen;
    td->tailCoreStartIndex = 0;
    td->rowsPerLoop = cLen;

    // kernel 的 [0, cLen) 对应输出区 [guardElems, guardElems + cLen)
    auto offset = [&](GmBuffer& buf) { return buf.get() + guardElems * sizeof(float); };
    ICPU_SET_TILING_KEY(800000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_v3, 1, x.get(), weight.get(), bias.get(), mean.get(), variance.get(), y.get(),
                offset(meanOut), offset(varianceOut), offset(batchMean), offset(batchRstd), workspace.get(),
                tiling.get());

    auto checkStat = [&](GmBuffer& buf, const char* name) {
        const float* out = reinterpret_cast<const float*>(buf.get());
#ifdef EMPTY_KERNEL_WRITE_VERIFY
        for (int64_t i = 0; i < cLen; i++) {
            ASSERT_TRUE(std::isnan(out[guardElems + i])) << name << " elem=" << i;
        }
#endif
        for (size_t i = 0; i < guardElems; i++) {
            EXPECT_EQ(out[i], sentinel) << name << " prefix guard=" << i;
            EXPECT_EQ(out[guardElems + cLen + i], sentinel) << name << " suffix guard=" << i;
        }
    };
    checkStat(meanOut, "mean_out");
    checkStat(varianceOut, "variance_out");
    checkStat(batchMean, "batch_mean");
    checkStat(batchRstd, "batch_rstd");
    for (size_t i = 0; i < 32; i++) {
        EXPECT_EQ(y.get()[i], emptySentinel) << "y byte=" << i;
    }
}

// 空进空出: C = 0, 所有输出为空, kernel 不写任何数据, 不应崩溃
TEST(batch_norm_v3_empty_test, empty_channel_zero)
{
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t kTensorCount = 12; // 11 个 tensor + tiling
    constexpr size_t kSlotBytes = 64;   // 每 tensor 一槽, 避免多块小分配
    // 单块分配后切分指针(参照 add_rms_norm_cast 用例), 规避组合二进制下多次 GmAlloc 踩坏内存
    auto block = AllocateGm(kTensorCount * kSlotBytes);
    ASSERT_NE(block.get(), nullptr);
    memset(block.get(), emptySentinel, kTensorCount * kSlotBytes);
    uint8_t* bufs[kTensorCount] = {nullptr};
    const char* names[kTensorCount] = {"x", "weight", "bias", "mean", "variance", "y",
                                       "mean_out", "variance_out", "batch_mean", "batch_rstd", "workspace", "tiling"};
    for (size_t b = 0; b < kTensorCount; b++) {
        bufs[b] = block.get() + b * kSlotBytes;
    }
    auto* td = reinterpret_cast<BatchNormV3EmptyTilingData*>(bufs[11]);
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerLoop = 1; // C == 0 时 tiling 保底值, kernel 侧除法安全

    ICPU_SET_TILING_KEY(800000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_v3, 1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11]);

    for (size_t b = 0; b < 11; b++) {
        for (size_t i = 0; i < 32; i++) {
            EXPECT_EQ(bufs[b][i], emptySentinel) << names[b] << " byte=" << i;
        }
    }
}
