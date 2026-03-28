/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * 算子 Kernel/UT 交付与验证流程以仓库文档 docs/zh/develop/aicore_develop_guide.md 为准；
 * Ascend C API 语义见该指南概述中引用的官方接口文档。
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

#include "../../../op_kernel/relu_v3.cpp"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace std;

namespace {
// UINT1 mask：8 元素/字节；此处按字节内 bit0 起依次对应连续元素解包（与 CompareScalar 的 bit 序一致，见上述指南 → Ascend C 接口文档）。
inline bool ReluV3Uint1MaskBit(const uint8_t* mask, size_t elemIndex)
{
    return (mask[elemIndex >> 3] >> (elemIndex & 7U)) & 1U;
}
} // namespace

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

    std::memset(y, 0x5A, yBytes);
    std::memset(mask, 0xA5, maskBytes);

    // NOTE: This kernel UT directly invokes the concrete template instantiation
    // (relu_v3<ELEMENTWISE_TPL_SCH_MODE_X>), so we don't need the encoded tiling key
    // (which depends on AscendC host-side encoding symbols not linked in this UT binary).
    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    for (size_t i = 0; i < yBytes; ++i) {
        EXPECT_EQ(y[i], static_cast<uint8_t>(0x5A)) << "y byte i=" << i;
    }
    for (size_t i = 0; i < maskBytes; ++i) {
        EXPECT_EQ(mask[i], static_cast<uint8_t>(0xA5)) << "mask byte i=" << i;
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

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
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

// 其它 DTYPE_X 的 ICPU 用例见 relu_v3_icpu_ut_*.cpp（独立 OBJECT 目标，见本目录 CMakeLists.txt）。

// ─── all-negative boundary ─────────────────────────────────────────────────

TEST_F(relu_v3_kernel_test, sch_mode_1_all_negative_input_output_all_zero_mask_all_false)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = -static_cast<float>(i + 1); // all strictly negative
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

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(yHost[i], 0.0f) << "y[" << i << "] should be 0 for all-negative input";
        EXPECT_FALSE(ReluV3Uint1MaskBit(mask, i)) << "mask[" << i << "] must be false for negative input";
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

// ─── x=0 boundary: mask bit must be false (0 is not strictly > 0) ──────────

TEST_F(relu_v3_kernel_test, sch_mode_1_zero_boundary_mask_bit_is_false)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n, 0.0f);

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

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(yHost[i], 0.0f) << "relu(0) should be 0, i=" << i;
        // CompareScalar GT: (0 > 0) == false → mask bit must be 0
        EXPECT_FALSE(ReluV3Uint1MaskBit(mask, i)) << "mask bit for x=0 must be false, i=" << i;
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

// ─── multi-tile: tileNum=2, correct split across two iterations ─────────────

TEST_F(relu_v3_kernel_test, sch_mode_1_multi_tile_correct_split)
{
#ifdef __CCE_KT_TEST__
    // blockLen=256, totalLength=512 → 2 tiles processed by 1 core (loopCount=2)
    const uint32_t blockLen = 256;
    const uint32_t n = 512;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 2 == 0) ? -static_cast<float>(i) : static_cast<float>(i);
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
    tilingData->tailElementCount = static_cast<int64_t>(blockLen); // last tile is a full block
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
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

// ─── small element count: mask DMA padding (< 256 elems → < 32 mask bytes)

TEST_F(relu_v3_kernel_test, sch_mode_1_small_element_count_mask_dma_padding)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 48;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskAllocBytes = 32;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 2 == 0) ? -static_cast<float>(i + 1) : static_cast<float>(i + 1);
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskAllocBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));
    std::memcpy(x, xHost.data(), xBytes);
    std::memset(mask, 0, maskAllocBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = 256;
    tilingData->totalBlocks = 1;
    tilingData->blockNum = 1;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(n);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }
    for (size_t b = (n + 7) / 8; b < maskAllocBytes; ++b) {
        EXPECT_EQ(mask[b], 0) << "padding byte " << b << " must be zero";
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

// ─── all-positive boundary: y==x, mask all true ────────────────────────────

TEST_F(relu_v3_kernel_test, sch_mode_1_all_positive_input_all_pass_through)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = static_cast<float>(i + 1);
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

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(yHost[i], xHost[i]) << "y should equal x for positive input, i=" << i;
        EXPECT_TRUE(ReluV3Uint1MaskBit(mask, i)) << "mask must be true for positive input, i=" << i;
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

// ─── bigCore scheduling: loopCount=2, bigCoreCount=1 → core 0 processes 3 tiles

TEST_F(relu_v3_kernel_test, sch_mode_1_bigcore_path_3_tiles)
{
#ifdef __CCE_KT_TEST__
    const uint32_t blockLen = 256;
    const uint32_t n = 768;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 2 == 0) ? -static_cast<float>(i) : static_cast<float>(i);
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
    tilingData->totalBlocks = 3;
    tilingData->blockNum = 1;
    tilingData->loopCount = 2;
    tilingData->bigCoreCount = 1;
    tilingData->tailElementCount = static_cast<int64_t>(blockLen);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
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
