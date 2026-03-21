/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/relu_v3.cpp"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace std;

class relu_v3_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v3_kernel_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v3_kernel_test TearDown" << endl;
    }
};

TEST_F(relu_v3_kernel_test, sch_mode_0_no_compute)
{
#ifdef __CCE_KT_TEST__
    const size_t n = 8;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = 0;
    tilingData->blockLen = 256;
    tilingData->blockNum = 1;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_0>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_kernel_test, sch_mode_1_float_relu_matches_max_with_zero)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 3 == 0) ? (-1.0f * static_cast<float>(i)) : (0.5f * static_cast<float>(i));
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
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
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
