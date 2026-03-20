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
#include <cstring>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/relu_v3.cpp"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace std;

class relu_v3_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v3_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v3_test TearDown\n" << endl;
    }
};

namespace {
inline uint8_t GetBitLsbFirst(const uint8_t* data, size_t idx)
{
    return static_cast<uint8_t>((data[idx >> 3] >> (idx & 7U)) & 0x1U);
}

inline uint8_t GetBitMsbFirst(const uint8_t* data, size_t idx)
{
    return static_cast<uint8_t>((data[idx >> 3] >> (7U - (idx & 7U))) & 0x1U);
}
} // namespace

TEST_F(relu_v3_test, test_case_fp16_basic)
{
    const size_t elemNum = 256; // keep 8-aligned and 256-aligned for mask/tile convenience
    const size_t xByteSize = elemNum * sizeof(half);
    const size_t yByteSize = elemNum * sizeof(half);
    const size_t maskByteSize = elemNum / 8;
    const size_t tilingDataSize = sizeof(ReluV3TilingData);
    const uint32_t numBlocks = 1;

    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(xByteSize));
    uint8_t* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(yByteSize));
    uint8_t* mask = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(maskByteSize));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024 * 1024));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(mask, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    vector<half> xHost(elemNum);
    vector<half> yHost(elemNum);
    vector<float> yRef(elemNum);
    vector<uint8_t> maskRef(elemNum);
    vector<uint8_t> maskHost(maskByteSize);

    const float pattern[8] = {-3.0F, -1.0F, 0.0F, 1.0F, 5.0F, -7.0F, 8.0F, 0.0F};
    for (size_t i = 0; i < elemNum; ++i) {
        const float v = pattern[i % 8U];
        xHost[i] = static_cast<half>(v);
        yRef[i] = v > 0.0F ? v : 0.0F;
        maskRef[i] = static_cast<uint8_t>(v > 0.0F ? 1U : 0U);
    }
    std::memcpy(x, xHost.data(), xByteSize);
    std::memset(y, 0, yByteSize);
    std::memset(mask, 0, maskByteSize);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tiling);
    tilingData->totalLength = static_cast<int64_t>(elemNum);
    tilingData->blockLen = static_cast<int64_t>(elemNum);
    tilingData->totalBlocks = 1;
    tilingData->blockNum = 1;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(elemNum);
    tilingData->tmpBufMode = 0;

    auto ReluV3Kernel = [](GM_ADDR inX, GM_ADDR outY, GM_ADDR outMask, GM_ADDR ws, GM_ADDR tl) {
        ::relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(inX, outY, outMask, ws, tl);
    };

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(ReluV3Kernel, numBlocks, x, y, mask, workspace, reinterpret_cast<uint8_t*>(tilingData));

    std::memcpy(yHost.data(), y, yByteSize);
    std::memcpy(maskHost.data(), mask, maskByteSize);

    for (size_t i = 0; i < elemNum; ++i) {
        const float yActual = static_cast<float>(yHost[i]);
        EXPECT_NEAR(yActual, yRef[i], 1e-3F);
    }

    // Different targets may expose packed-bit order differently, accept either but enforce correctness.
    bool matchLsbFirst = true;
    bool matchMsbFirst = true;
    for (size_t i = 0; i < elemNum; ++i) {
        if (GetBitLsbFirst(maskHost.data(), i) != maskRef[i]) {
            matchLsbFirst = false;
        }
        if (GetBitMsbFirst(maskHost.data(), i) != maskRef[i]) {
            matchMsbFirst = false;
        }
    }
    EXPECT_TRUE(matchLsbFirst || matchMsbFirst);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
