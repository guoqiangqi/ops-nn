/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "clamped_swiglu_grad_tiling_def.h"
#define __CLAMPED_SWIGLU_GRAD_TILING_KEY_H__
#include "../../../../op_kernel/arch35/clamped_swiglu_grad_tiling_key.h"
#include "../../../../op_kernel/arch35/clamped_swiglu_grad.cpp"

using namespace std;
using namespace ClampedSwigluGradOps;

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
static void clamped_swiglu_grad_kernel(
    GM_ADDR dy, GM_ADDR x, GM_ADDR topkWeightOptional, GM_ADDR yOrigin, GM_ADDR availTokenOptional, GM_ADDR dxOut,
    GM_ADDR dTopWeightsOutOptional, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);
    ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT> op;
    op.Init(
        dy, x, topkWeightOptional, yOrigin, availTokenOptional, dxOut, dTopWeightsOutOptional, workspace, &tilingData);
    op.Process();
}

class clamped_swiglu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "clamped_swiglu_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "clamped_swiglu_grad_test TearDown\n" << endl; }
};

TEST_F(clamped_swiglu_grad_test, test_case_fp32_no_clamp_no_topk_no_avail)
{
    int64_t T = 4;
    int64_t H = 16;
    int64_t dim2H = 32;
    size_t dySize = T * H * sizeof(float);
    size_t xSize = T * dim2H * sizeof(float);
    size_t dxSize = T * dim2H * sizeof(float);

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dySize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dxOut = (uint8_t*)AscendC::GmAlloc(dxSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(sizeof(ClampedSwigluGradTilingData));

    ClampedSwigluGradTilingData* td = reinterpret_cast<ClampedSwigluGradTilingData*>(tilingBuf);
    td->coreNumAll = 1;
    td->totalRows = T;
    td->H = H;
    td->blkH = T;
    td->splitHidden = 0;
    td->clampLimit = 0.0f;
    td->blockFactor = T;
    td->groupIndexG = 0;
    td->ubChunkH = 16;
    td->numChunksPerRow = 1;

    ReadFile("./clamped_swiglu_grad_data/input_dy.bin", dySize, dy, dySize);
    ReadFile("./clamped_swiglu_grad_data/input_x.bin", xSize, x, xSize);

    auto KernelFunc = [](GM_ADDR dy, GM_ADDR x, GM_ADDR topk, GM_ADDR yO, GM_ADDR avail, GM_ADDR dx, GM_ADDR dw,
                         GM_ADDR ws, GM_ADDR t) {
        clamped_swiglu_grad_kernel<float, 0, 0, 0, 0>(dy, x, topk, yO, avail, dx, dw, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, 1, dy, x, nullptr, nullptr, nullptr, dxOut, nullptr, workspace, (uint8_t*)td);
    WriteFile("./clamped_swiglu_grad_data/output_fp32_no_clamp.bin", dxOut, dxSize);

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(dxOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}

TEST_F(clamped_swiglu_grad_test, test_case_fp16_no_clamp_no_topk_no_avail)
{
    int64_t T = 4;
    int64_t H = 16;
    int64_t dim2H = 32;
    size_t dySize = T * H * sizeof(uint16_t);
    size_t xSize = T * dim2H * sizeof(uint16_t);
    size_t dxSize = T * dim2H * sizeof(uint16_t);

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dySize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dxOut = (uint8_t*)AscendC::GmAlloc(dxSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(sizeof(ClampedSwigluGradTilingData));

    ClampedSwigluGradTilingData* td = reinterpret_cast<ClampedSwigluGradTilingData*>(tilingBuf);
    td->coreNumAll = 1;
    td->totalRows = T;
    td->H = H;
    td->blkH = T;
    td->splitHidden = 0;
    td->clampLimit = 0.0f;
    td->blockFactor = T;
    td->groupIndexG = 0;
    td->ubChunkH = 16;
    td->numChunksPerRow = 1;

    ReadFile("./clamped_swiglu_grad_data/input_dy_fp16.bin", dySize, dy, dySize);
    ReadFile("./clamped_swiglu_grad_data/input_x_fp16.bin", xSize, x, xSize);

    auto KernelFunc = [](GM_ADDR dy, GM_ADDR x, GM_ADDR topk, GM_ADDR yO, GM_ADDR avail, GM_ADDR dx, GM_ADDR dw,
                         GM_ADDR ws, GM_ADDR t) {
        clamped_swiglu_grad_kernel<half, 0, 0, 0, 0>(dy, x, topk, yO, avail, dx, dw, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, 1, dy, x, nullptr, nullptr, nullptr, dxOut, nullptr, workspace, (uint8_t*)td);
    WriteFile("./clamped_swiglu_grad_data/output_fp16_no_clamp.bin", dxOut, dxSize);

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(dxOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}

TEST_F(clamped_swiglu_grad_test, test_case_fp32_with_clamp)
{
    int64_t T = 4;
    int64_t H = 16;
    int64_t dim2H = 32;
    size_t dySize = T * H * sizeof(float);
    size_t xSize = T * dim2H * sizeof(float);
    size_t dxSize = T * dim2H * sizeof(float);

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dySize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* dxOut = (uint8_t*)AscendC::GmAlloc(dxSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(sizeof(ClampedSwigluGradTilingData));

    ClampedSwigluGradTilingData* td = reinterpret_cast<ClampedSwigluGradTilingData*>(tilingBuf);
    td->coreNumAll = 1;
    td->totalRows = T;
    td->H = H;
    td->blkH = T;
    td->splitHidden = 0;
    td->clampLimit = 3.0f;
    td->blockFactor = T;
    td->groupIndexG = 0;
    td->ubChunkH = 16;
    td->numChunksPerRow = 1;

    ReadFile("./clamped_swiglu_grad_data/input_dy.bin", dySize, dy, dySize);
    ReadFile("./clamped_swiglu_grad_data/input_x.bin", xSize, x, xSize);

    auto KernelFunc = [](GM_ADDR dy, GM_ADDR x, GM_ADDR topk, GM_ADDR yO, GM_ADDR avail, GM_ADDR dx, GM_ADDR dw,
                         GM_ADDR ws, GM_ADDR t) {
        clamped_swiglu_grad_kernel<float, 1, 0, 0, 0>(dy, x, topk, yO, avail, dx, dw, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, 1, dy, x, nullptr, nullptr, nullptr, dxOut, nullptr, workspace, (uint8_t*)td);
    WriteFile("./clamped_swiglu_grad_data/output_fp32_with_clamp.bin", dxOut, dxSize);

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(dxOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}