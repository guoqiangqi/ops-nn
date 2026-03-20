/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * ICPU UT for relu_v3 with DTYPE_X=int32_t (tmpBufMode=1). Built as opkernel_relu_v3_int32.
 */

#include <algorithm>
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
#define RELU_V3_KERNEL_ENTRY relu_v3_icpu_int32
#include "../../../op_kernel/relu_v3.cpp"
#undef RELU_V3_KERNEL_ENTRY
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace std;

class relu_v3_int32_icpu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v3_int32_icpu_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v3_int32_icpu_test TearDown" << endl;
    }
};

TEST_F(relu_v3_int32_icpu_test, sch_mode_1_relu_matches_max_with_zero)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(int32_t);
    const size_t yBytes = n * sizeof(int32_t);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<int32_t> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        int32_t v = static_cast<int32_t>(static_cast<int>(i % 7) - 3); // small range, exact in float
        xHost[i] = v;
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
    tilingData->tmpBufMode = 1;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_int32<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<int32_t> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        int32_t xi = xHost[i];
        int32_t want = std::max(xi, static_cast<int32_t>(0));
        EXPECT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = static_cast<float>(xi) > 0.0f;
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

TEST_F(relu_v3_int32_icpu_test, sch_mode_1_boundary_large_values)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(int32_t);
    const size_t yBytes = n * sizeof(int32_t);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    constexpr int32_t kInt32Min = -2147483647 - 1;
    constexpr int32_t kInt32Max = 2147483647;
    const int32_t boundaryVals[] = {kInt32Min, -1, 0, 1, kInt32Max, 16777217, -16777217};
    vector<int32_t> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = boundaryVals[i % 7];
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
    tilingData->tmpBufMode = 1;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_int32<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<int32_t> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        int32_t xi = xHost[i];
        int32_t want = std::max(xi, static_cast<int32_t>(0));
        EXPECT_EQ(yHost[i], want) << "i=" << i << " xi=" << xi;
        const bool wantMask = xi > 0;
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

TEST_F(relu_v3_int32_icpu_test, sch_mode_1_multi_tile_correct_split)
{
#ifdef __CCE_KT_TEST__
    const uint32_t blockLen = 256;
    const uint32_t n = 512;
    const size_t xBytes = n * sizeof(int32_t);
    const size_t yBytes = n * sizeof(int32_t);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<int32_t> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        int32_t v = static_cast<int32_t>(static_cast<int>(i % 7) - 3);
        xHost[i] = v;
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
    tilingData->tmpBufMode = 1;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3_icpu_int32<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<int32_t> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        int32_t xi = xHost[i];
        int32_t want = std::max(xi, static_cast<int32_t>(0));
        EXPECT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = static_cast<float>(xi) > 0.0f;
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
