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
 * \file test_wts_arq.cpp
 * \brief WtsARQ kernel core-path UT (tikicpulib CPU simulation, AIV mode).
 *
 * Coverage (DESIGN.md §3.5/§3.6 compute chain, spec.yaml math_semantics):
 *   - scale two branches: sym (offset_flag=false) / offset (true)
 *   - eps fallback (zero range -> scale = 1.0)
 *   - offset computation, clamp to [-128,127], round (CAST_RINT)
 *   - broadcast copy-in dispatch: OneDim scalar Duplicate / DataCopyPad /
 *     NDDMA (brcMode=1) / UB Broadcast (brcMode=2)
 *   - fp32 direct path and fp16 cast-in/cast-out path
 *   - multi-tile loop, multi-core split, empty tensor early exit
 *
 * Golden is computed in fp32 mirroring the kernel op order (Muls by reciprocal
 * constants, real Div, rint = round-half-to-even == CAST_RINT), so fp32 cases
 * compare bit-exact; fp16 cases compare with 3e-3 abs tolerance (output cast
 * to half by CAST_RINT).
 */
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#endif

#include "../../../op_kernel/arch35/wts_arq_kernel.h"

using namespace std;

namespace {

constexpr float kEps = 1.1920929e-07f;
constexpr int64_t kPerBufElems = 4096; // sim UB is large; only used for InitBuffer sizing

// Golden mirrors the kernel VF op order exactly (fp32):
//   clip: wmin=min(w_min,0), wmax=max(w_max,0)
//   scale: sym -> max(|wmin|*(1/128), wmax*(1/127)); offset -> wmax*(1/255) - wmin*(1/255)
//   eps fallback: scale < eps -> 1.0
//   offset: -rint(wmin/scale) - 128
//   q = clamp(rint(w/scale) [+ offset], -128, 127) [- offset]; y = q * scale
float GoldenWtsArq(float w, float wMin, float wMax, bool offsetFlag)
{
    const float c255 = 1.0f / 255.0f;
    const float c128 = 1.0f / 128.0f;
    const float c127 = 1.0f / 127.0f;
    const float wmin = std::min(wMin, 0.0f);
    const float wmax = std::max(wMax, 0.0f);
    float scale;
    if (offsetFlag) {
        scale = wmax * c255 - wmin * c255;
    } else {
        scale = std::max(std::fabs(wmin) * c128, wmax * c127);
    }
    if (scale < kEps) {
        scale = 1.0f;
    }
    float offset = 0.0f;
    if (offsetFlag) {
        offset = std::rint(wmin / scale) * -1.0f + -128.0f;
    }
    float q = std::rint(w / scale);
    if (offsetFlag) {
        q = q + offset;
    }
    q = std::max(q, -128.0f);
    q = std::min(q, 127.0f);
    if (offsetFlag) {
        q = q - offset;
    }
    return q * scale;
}

template <uint32_t RANK>
void FillTiling(WtsArqTilingData<RANK>* td, const std::vector<int64_t>& paddedDims,
                const std::vector<int64_t>& paddedMinStrides, int64_t ubSplitAxis, int64_t ubFormer, int64_t ubOuter,
                int64_t ubTail, int64_t fusedProduct, int64_t blockFormer, int64_t blockNum, int64_t blockTail,
                uint32_t shapeLen, uint32_t brcMode, uint32_t offsetFlag)
{
    for (uint32_t d = 0; d < RANK; d++) {
        td->dims[d] = paddedDims[d];
        td->minStrides[d] = paddedMinStrides[d];
        td->maxStrides[d] = paddedMinStrides[d]; // w_min/w_max share shape/strides
    }
    td->ubSplitAxis = ubSplitAxis;
    td->ubFormer = ubFormer;
    td->ubOuter = ubOuter;
    td->ubTail = ubTail;
    td->fusedProduct = fusedProduct;
    td->blockFormer = blockFormer;
    td->blockNum = blockNum;
    td->blockTail = blockTail;
    td->perBufElems = kPerBufElems;
    td->shapeLen = shapeLen;
    td->schMode = 0;
    td->brcMode = brcMode;
    td->offsetFlag = offsetFlag;
    td->numBits = 8;
    td->coreNum = static_cast<uint32_t>(blockNum);
    td->eps = kEps;
}

template <typename T, uint32_t RANK>
void WtsArqKernelRun(GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    const WtsArqTilingData<RANK>* td = reinterpret_cast<const WtsArqTilingData<RANK>*>(tiling);
    WtsArq::WtsArqKernel<T, RANK> op;
    op.Init(w, w_min, w_max, y, td);
    op.Process();
}

struct GmBufs {
    uint8_t* w;
    uint8_t* wMin;
    uint8_t* wMax;
    uint8_t* y;
    uint8_t* workspace;
    uint8_t* tiling;
};

template <uint32_t RANK>
GmBufs AllocGm(size_t wBytes, size_t rangeBytes)
{
    GmBufs bufs;
    bufs.w = (uint8_t*)AscendC::GmAlloc(wBytes);
    bufs.wMin = (uint8_t*)AscendC::GmAlloc(rangeBytes);
    bufs.wMax = (uint8_t*)AscendC::GmAlloc(rangeBytes);
    bufs.y = (uint8_t*)AscendC::GmAlloc(wBytes);
    bufs.workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    bufs.tiling = (uint8_t*)AscendC::GmAlloc(sizeof(WtsArqTilingData<RANK>));
    return bufs;
}

void FreeGm(GmBufs& bufs)
{
    AscendC::GmFree(bufs.w);
    AscendC::GmFree(bufs.wMin);
    AscendC::GmFree(bufs.wMax);
    AscendC::GmFree(bufs.y);
    AscendC::GmFree(bufs.workspace);
    AscendC::GmFree(bufs.tiling);
}

} // namespace

class wts_arq_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "wts_arq_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "wts_arq_test TearDown\n" << endl; }
};

// OneDim scalar broadcast, sym scale (offset_flag=false): w=[64], w_min=[-1], w_max=[1]
TEST_F(wts_arq_test, onedim_scalar_broadcast_sym_fp32)
{
    const int64_t n = 64;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -2.0f + 0.05f * i;
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = -1.0f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 1.0f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], -1.0f, 1.0f, false)) << "index " << i;
    }
    FreeGm(bufs);
}

// OneDim scalar broadcast, offset scale (offset_flag=true): w_min=[-0.5], w_max=[1.0]
TEST_F(wts_arq_test, onedim_scalar_broadcast_offset_fp32)
{
    const int64_t n = 64;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        // pattern chosen to keep w/scale away from exact .5 rounding ties (CAST_RINT
        // on a tie is division-ulp sensitive; verified tie-free for scale=1.5/255)
        wBuf[i] = -1.3f + 0.041f * i;
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = -0.5f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 1.0f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 1);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], -0.5f, 1.0f, true)) << "index " << i;
    }
    FreeGm(bufs);
}

// eps fallback: w_min == w_max == 0 -> scale = 1.0; w = 200 -> y = 127 (round + clamp)
TEST_F(wts_arq_test, eps_fallback_zero_range_fp32)
{
    const int64_t n = 8;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = 200.0f;
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = 0.0f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 0.0f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], 127.0f) << "index " << i;
    }
    FreeGm(bufs);
}

// OneDim per-element range (no broadcast): plain DataCopyPad copy-in for w_min/w_max.
// Guards the isScalar fix: shapeLen==1 with real stride 1 must NOT take the Duplicate path.
TEST_F(wts_arq_test, onedim_per_element_range_fp32)
{
    const int64_t n = 64;
    auto bufs = AllocGm<4>(n * sizeof(float), n * sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    float* minBuf = reinterpret_cast<float*>(bufs.wMin);
    float* maxBuf = reinterpret_cast<float*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -2.0f + 0.05f * i;
        minBuf[i] = wBuf[i] - 0.5f;
        maxBuf[i] = wBuf[i] + 0.5f;
    }

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 1}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], minBuf[i], maxBuf[i], false)) << "index " << i;
    }
    FreeGm(bufs);
}

// NDDMA broadcast (brcMode=1): collapsed [2,16], w_min/w_max [1,16] broadcast on axis 0, fp32
TEST_F(wts_arq_test, nddma_broadcast_fp32)
{
    const int64_t rows = 2;
    const int64_t cols = 16;
    const int64_t n = rows * cols;
    auto bufs = AllocGm<4>(n * sizeof(float), cols * sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    float* minBuf = reinterpret_cast<float*>(bufs.wMin);
    float* maxBuf = reinterpret_cast<float*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -1.5f + 0.02f * i;
    }
    for (int64_t j = 0; j < cols; j++) {
        minBuf[j] = -0.5f - 0.05f * j;
        maxBuf[j] = 0.8f + 0.04f * j;
    }

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, rows, cols}, {0, 0, 0, 1}, 2, rows, 1, rows, 1, 1, 1, 1, 2, WTS_ARQ_BRC_NDDMA, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        const int64_t j = i % cols;
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], minBuf[j], maxBuf[j], false)) << "index " << i;
    }
    FreeGm(bufs);
}

// UB Broadcast (brcMode=2): compact NDDMA copy + UB Broadcast expand, fp16 path
TEST_F(wts_arq_test, ub_broadcast_fp16)
{
    const int64_t rows = 2;
    const int64_t cols = 16;
    const int64_t n = rows * cols;
    auto bufs = AllocGm<4>(n * sizeof(half), cols * sizeof(half));
    half* wBuf = reinterpret_cast<half*>(bufs.w);
    half* minBuf = reinterpret_cast<half*>(bufs.wMin);
    half* maxBuf = reinterpret_cast<half*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = half(-1.0f + 0.05f * i);
    }
    for (int64_t j = 0; j < cols; j++) {
        minBuf[j] = half(-0.5f - 0.03f * j);
        maxBuf[j] = half(0.6f + 0.02f * j);
    }

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, rows, cols}, {0, 0, 0, 1}, 2, rows, 1, rows, 1, 1, 1, 1, 2, WTS_ARQ_BRC_UB, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<half, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    half* yBuf = reinterpret_cast<half*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        const int64_t j = i % cols;
        const float expected = GoldenWtsArq(float(wBuf[i]), float(minBuf[j]), float(maxBuf[j]), false);
        EXPECT_NEAR(float(yBuf[i]), expected, 3e-3f) << "index " << i;
    }
    FreeGm(bufs);
}

// fp16 OneDim per-element range: DataCopyPad copy-in + cast in/out path (no broadcast)
TEST_F(wts_arq_test, onedim_per_element_range_fp16)
{
    const int64_t n = 64;
    auto bufs = AllocGm<4>(n * sizeof(half), n * sizeof(half));
    half* wBuf = reinterpret_cast<half*>(bufs.w);
    half* minBuf = reinterpret_cast<half*>(bufs.wMin);
    half* maxBuf = reinterpret_cast<half*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        const float wVal = -1.0f + 0.03f * i;
        wBuf[i] = half(wVal);
        minBuf[i] = half(wVal - 0.25f);
        maxBuf[i] = half(wVal + 0.25f);
    }

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 1}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<half, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    half* yBuf = reinterpret_cast<half*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        const float expected = GoldenWtsArq(float(wBuf[i]), float(minBuf[i]), float(maxBuf[i]), false);
        EXPECT_NEAR(float(yBuf[i]), expected, 3e-3f) << "index " << i;
    }
    FreeGm(bufs);
}

// Multi-tile loop: w=[192] split into 3 tiles of 64, single core (tile loop + event flags)
TEST_F(wts_arq_test, multi_tile_loop_fp32)
{
    const int64_t n = 192;
    const int64_t tile = 64;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -2.0f + 0.02f * i;
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = -1.2f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 0.9f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, tile, 3, tile, 3, 3, 1, 3, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], -1.2f, 0.9f, false)) << "index " << i;
    }
    FreeGm(bufs);
}

// Multi-core: w=[128] split into 2 tiles, blockDim=2 (blockFormer=1, blockTail=1)
TEST_F(wts_arq_test, multi_core_fp32)
{
    const int64_t n = 128;
    const int64_t tile = 64;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -1.0f + 0.01f * i;
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = -0.7f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 1.1f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, tile, 2, tile, 2, 1, 2, 1, 1, WTS_ARQ_BRC_NONE, 0);
    td->coreNum = 2;

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 2, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], -0.7f, 1.1f, false)) << "index " << i;
    }
    FreeGm(bufs);
}

// Empty tensor: fusedProduct == 0 -> kernel exits without touching y
TEST_F(wts_arq_test, empty_tensor_no_write)
{
    const int64_t n = 8;
    auto bufs = AllocGm<4>(n * sizeof(float), sizeof(float));
    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        yBuf[i] = 777.0f; // sentinel
    }
    reinterpret_cast<float*>(bufs.wMin)[0] = -1.0f;
    reinterpret_cast<float*>(bufs.wMax)[0] = 1.0f;

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, 0}, {0, 0, 0, 0}, 3, 0, 0, 0, 0, 0, 1, 0, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    for (int64_t i = 0; i < n; i++) {
        EXPECT_FLOAT_EQ(yBuf[i], 777.0f) << "index " << i;
    }
    FreeGm(bufs);
}

// RANK=8 template: collapsed shapeLen=5 with NDDMA broadcast (WithoutLoop)
TEST_F(wts_arq_test, rank8_template_nddma_fp32)
{
    // collapsed dims [2,3,2,3,2] padded to RANK=8; w_min [1,3,1,3,1] (broadcast axes 0/2/4)
    const std::vector<int64_t> dims = {1, 1, 1, 2, 3, 2, 3, 2};
    const std::vector<int64_t> minStrides = {0, 0, 0, 0, 3, 0, 1, 0};
    int64_t n = 1;
    for (const int64_t d : dims) {
        n *= d;
    }
    int64_t rangeNum = 1; // w_min element count = product of non-broadcast dims
    for (size_t d = 0; d < dims.size(); d++) {
        rangeNum *= (minStrides[d] == 0 && d >= 3) ? 1 : dims[d];
    }
    auto bufs = AllocGm<8>(n * sizeof(float), rangeNum * sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    float* minBuf = reinterpret_cast<float*>(bufs.wMin);
    float* maxBuf = reinterpret_cast<float*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -1.0f + 0.01f * i;
    }
    // w_min storage layout: shape [1,3,1,3,1] contiguous -> 9 elements
    for (int64_t i = 0; i < rangeNum; i++) {
        minBuf[i] = -0.4f - 0.02f * i;
        maxBuf[i] = 0.5f + 0.03f * i;
    }

    auto* td = reinterpret_cast<WtsArqTilingData<8>*>(bufs.tiling);
    FillTiling<8>(td, dims, minStrides, 3, 2, 1, 2, 1, 1, 1, 1, 5, WTS_ARQ_BRC_NDDMA, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 8>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    // golden: index decompose over collapsed dims [2,3,2,3,2]; w_min index over [3,3]
    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        int64_t tmp = i;
        int64_t coord[5];
        for (int d = 4; d >= 0; d--) {
            coord[d] = tmp % dims[3 + d];
            tmp /= dims[3 + d];
        }
        const int64_t rangeIdx = coord[1] * 3 + coord[3]; // axes 1 and 3 keep real stride
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], minBuf[rangeIdx], maxBuf[rangeIdx], false)) << "index " << i;
    }
    FreeGm(bufs);
}

// UB Broadcast (brcMode=2) fp32 path: compact NDDMA copy into B_CAST + UB Broadcast into B_MIN/B_MAX
TEST_F(wts_arq_test, ub_broadcast_fp32)
{
    const int64_t rows = 2;
    const int64_t cols = 16;
    const int64_t n = rows * cols;
    auto bufs = AllocGm<4>(n * sizeof(float), cols * sizeof(float));
    float* wBuf = reinterpret_cast<float*>(bufs.w);
    float* minBuf = reinterpret_cast<float*>(bufs.wMin);
    float* maxBuf = reinterpret_cast<float*>(bufs.wMax);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = -1.1f + 0.03f * i;
    }
    for (int64_t j = 0; j < cols; j++) {
        minBuf[j] = -0.6f - 0.04f * j;
        maxBuf[j] = 0.7f + 0.05f * j;
    }

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, rows, cols}, {0, 0, 0, 1}, 2, rows, 1, rows, 1, 1, 1, 1, 2, WTS_ARQ_BRC_UB, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<float, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    float* yBuf = reinterpret_cast<float*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        const int64_t j = i % cols;
        EXPECT_FLOAT_EQ(yBuf[i], GoldenWtsArq(wBuf[i], minBuf[j], maxBuf[j], false)) << "index " << i;
    }
    FreeGm(bufs);
}

// fp16 OneDim scalar broadcast: LoadScalarExpand half path (Cast up + GetValue + Duplicate fill)
TEST_F(wts_arq_test, onedim_scalar_broadcast_fp16)
{
    const int64_t n = 64;
    auto bufs = AllocGm<4>(n * sizeof(half), sizeof(half));
    half* wBuf = reinterpret_cast<half*>(bufs.w);
    for (int64_t i = 0; i < n; i++) {
        wBuf[i] = half(-0.9f + 0.028f * i);
    }
    reinterpret_cast<half*>(bufs.wMin)[0] = half(-0.75f);
    reinterpret_cast<half*>(bufs.wMax)[0] = half(0.5f);

    auto* td = reinterpret_cast<WtsArqTilingData<4>*>(bufs.tiling);
    FillTiling<4>(td, {1, 1, 1, n}, {0, 0, 0, 0}, 3, n, 1, n, 1, 1, 1, 1, 1, WTS_ARQ_BRC_NONE, 0);

    auto kernel = [](GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
        WtsArqKernelRun<half, 4>(w, w_min, w_max, y, ws, tiling);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, bufs.w, bufs.wMin, bufs.wMax, bufs.y, bufs.workspace, bufs.tiling);

    half* yBuf = reinterpret_cast<half*>(bufs.y);
    for (int64_t i = 0; i < n; i++) {
        const float expected = GoldenWtsArq(float(wBuf[i]), -0.75f, 0.5f, false);
        EXPECT_NEAR(float(yBuf[i]), expected, 3e-3f) << "index " << i;
    }
    FreeGm(bufs);
}
