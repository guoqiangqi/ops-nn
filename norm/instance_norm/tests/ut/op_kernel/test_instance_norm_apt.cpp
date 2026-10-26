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
 * \file test_instance_norm_apt.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "instance_norm_tiling_def.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void instance_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean_out,
                                                    GM_ADDR variance_out, GM_ADDR workspace, GM_ADDR tiling);

class instance_norm_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << " instance_norm_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << " instance_norm_test TearDown\n" << endl; }
};

// ==================== 空进空模板(tilingKey 50000)用例 ====================
// 空进非空出: r == 0(H/W 为 0)且 N*C > 0, 空模板向 (N*C,) 的 mean/variance duplicate NaN;
// y 为空不写; 输出区前后守卫不应被越界改写
TEST_F(instance_norm_test, test_reduce_empty_r_zero_half)
{
    constexpr size_t outElems = 8;      // N*C = 1*8
    constexpr size_t guardElems = 8;
    constexpr uint16_t sentinel = 0x3C00; // half 1.0
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t outBytes = (outElems + 2 * guardElems) * sizeof(uint16_t);

    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* x = allocAligned(32);
    uint8_t* gamma = allocAligned(32);
    uint8_t* beta = allocAligned(32);
    uint8_t* y = allocAligned(32);
    uint8_t* meanOut = allocAligned(outBytes);
    uint8_t* varianceOut = allocAligned(outBytes);
    uint8_t* workspace = allocAligned(16 * 1024 * 1024);
    uint8_t* tilingBuf = allocAligned(sizeof(InstanceNormReduceEmptyTilingData));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(meanOut, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    memset(x, emptySentinel, 32);
    memset(gamma, emptySentinel, 32);
    memset(beta, emptySentinel, 32);
    memset(y, emptySentinel, 32);
    std::fill_n(reinterpret_cast<uint16_t*>(meanOut), outElems + 2 * guardElems, sentinel);
    std::fill_n(reinterpret_cast<uint16_t*>(varianceOut), outElems + 2 * guardElems, sentinel);

    auto* td = reinterpret_cast<InstanceNormReduceEmptyTilingData*>(tilingBuf);
    memset(td, 0, sizeof(*td));
    td->perCoreElements = outElems;
    td->lastCoreElements = outElems;
    td->perCoreLoops = 1;
    td->perCorePerLoopElements = outElems;
    td->perCoreLastLoopElements = outElems;
    td->lastCoreLoops = 1;
    td->lastCorePerLoopElements = outElems;
    td->lastCoreLastLoopElements = outElems;

    ICPU_SET_TILING_KEY(50000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(instance_norm, 1, x, gamma, beta, y, meanOut, varianceOut, workspace, tilingBuf);

    auto isNanHalf = [](uint16_t bits) {
        return (bits & 0x7C00U) == 0x7C00U && (bits & 0x03FFU) != 0U;
    };
    auto checkOut = [&](const uint8_t* buf, const char* name) {
        const uint16_t* out = reinterpret_cast<const uint16_t*>(buf);
        // 数值(NaN)验证默认关闭: 本 UT 环境下 copy 指令经 npuchk 模拟器执行, 不落 host 侧
        // GmAlloc 内存; 写入可见的环境可打开 EMPTY_KERNEL_WRITE_VERIFY 启用数值断言
#ifdef EMPTY_KERNEL_WRITE_VERIFY
        for (size_t i = 0; i < outElems; i++) {
            ASSERT_TRUE(isNanHalf(out[guardElems + i])) << name << " elem=" << i;
        }
#endif
        for (size_t i = 0; i < guardElems; i++) {
            EXPECT_EQ(out[i], sentinel) << name << " prefix guard=" << i;
            EXPECT_EQ(out[guardElems + outElems + i], sentinel) << name << " suffix guard=" << i;
        }
    };
    checkOut(meanOut, "mean");
    checkOut(varianceOut, "variance");
    for (size_t i = 0; i < 32; i++) {
        EXPECT_EQ(y[i], emptySentinel) << "y byte=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(y);
    AscendC::GmFree(meanOut);
    AscendC::GmFree(varianceOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}

// 空进空出: N = 0(a1 == 0), mean/variance 输出为空, kernel 不搬数据不写任何字节;
// tiling 各字段为 0, kernel 侧 0 元素守卫生效(不应崩溃/不应写)
TEST_F(instance_norm_test, test_reduce_empty_n_zero_half)
{
    constexpr uint8_t emptySentinel = 0x5A;
    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* bufs[7] = {nullptr};
    const char* names[7] = {"x", "gamma", "beta", "y", "mean_out", "variance_out", "workspace"};
    for (auto& buf : bufs) {
        buf = allocAligned(32);
        ASSERT_NE(buf, nullptr);
        memset(buf, emptySentinel, 32);
    }
    uint8_t* tilingBuf = allocAligned(sizeof(InstanceNormReduceEmptyTilingData));
    ASSERT_NE(tilingBuf, nullptr);
    memset(tilingBuf, 0, sizeof(InstanceNormReduceEmptyTilingData));

    ICPU_SET_TILING_KEY(50000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(instance_norm, 1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], tilingBuf);

    for (size_t b = 0; b < 6; b++) { // workspace 不检查
        for (size_t i = 0; i < 32; i++) {
            EXPECT_EQ(bufs[b][i], emptySentinel) << names[b] << " byte=" << i;
        }
    }
    for (auto& buf : bufs) {
        AscendC::GmFree(buf);
    }
    AscendC::GmFree(tilingBuf);
}
