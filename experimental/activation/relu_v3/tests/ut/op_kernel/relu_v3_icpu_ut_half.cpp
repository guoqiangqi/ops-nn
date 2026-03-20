/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * ICPU UT for relu_v3 with DTYPE_X=half. Source must be relu_v3_icpu_ut_half.cpp (not test_relu_v3*.cpp).
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "relu_v3_icpu_ut_common.h"
// 与 float 的 relu_v3 内核区分符号，避免链入 nn_op_kernel_ut 时 ODR 合并成单一实现。
#define RELU_V3_KERNEL_ENTRY relu_v3_icpu_half
#include "../../../op_kernel/relu_v3.cpp"
#undef RELU_V3_KERNEL_ENTRY
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace std;

class relu_v3_half_icpu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v3_half_icpu_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v3_half_icpu_test TearDown" << endl;
    }
};

TEST_F(relu_v3_half_icpu_test, sch_mode_1_relu_matches_max_with_zero)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(half);
    const size_t yBytes = n * sizeof(half);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<half> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = static_cast<half>((i % 3 == 0) ? -static_cast<float>(i) : 0.5f * static_cast<float>(i));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));
    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = static_cast<int64_t>(n);
    tilingData->totalBlocks = 1;
    tilingData->blockNum = 1;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(n);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_half<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<half> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        half want = static_cast<half>(std::fmax(static_cast<float>(xHost[i]), 0.0f));
        EXPECT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = static_cast<float>(xHost[i]) > 0.0f;
        EXPECT_EQ(ReluV3IcpuUint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_half_icpu_test, sch_mode_1_all_negative_output_zero_mask_false)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(half);
    const size_t yBytes = n * sizeof(half);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<half> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = static_cast<half>(-static_cast<float>(i + 1));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));
    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = static_cast<int64_t>(n);
    tilingData->totalBlocks = 1;
    tilingData->blockNum = 1;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(n);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_half<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<half> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_EQ(static_cast<float>(yHost[i]), 0.0f) << "y should be 0 for negative input, i=" << i;
        EXPECT_FALSE(ReluV3IcpuUint1MaskBit(mask, i)) << "mask must be false for negative input, i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_half_icpu_test, sch_mode_1_multi_tile_correct_split)
{
#ifdef __CCE_KT_TEST__
    const uint32_t blockLen = 256;
    const uint32_t n = 512;
    const size_t xBytes = n * sizeof(half);
    const size_t yBytes = n * sizeof(half);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<half> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = static_cast<half>((i % 2 == 0) ? -static_cast<float>(i) : 0.5f * static_cast<float>(i));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));
    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = static_cast<int64_t>(blockLen);
    tilingData->totalBlocks = 2;
    tilingData->blockNum = 1;
    tilingData->loopCount = 2;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(blockLen);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_half<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<half> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        half want = static_cast<half>(std::fmax(static_cast<float>(xHost[i]), 0.0f));
        EXPECT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = static_cast<float>(xHost[i]) > 0.0f;
        EXPECT_EQ(ReluV3IcpuUint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}
