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
 * \file test_scatter_add_bwd.cpp
 * \brief
 */
#include <array>
#include <cstdint>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/arch22/scatter_add_bwd_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include <cstring>
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/scatter_add_bwd.cpp"

using namespace std;

class scatter_add_bwd_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_add_bwd_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_add_bwd_test TearDown\n" << endl; }
};

static void RunKernel(bool isBf16)
{
    constexpr uint32_t kD = 64; // y_grad 行数
    constexpr uint32_t kN = 32; // x 行数
    constexpr uint32_t kH = 64; // 隐藏维度
    constexpr uint32_t kBlockDim = 4;

    const size_t elem = isBf16 ? sizeof(bfloat16_t) : sizeof(half);
    size_t yGradSize = kD * kH * elem;
    size_t xSize = kN * kH * elem;
    size_t sSize = kN * elem;
    size_t indicesSize = kN * sizeof(int32_t);
    size_t xGradSize = xSize;
    size_t sGradSize = sSize;
    size_t tilingDataSize = sizeof(ScatterAddBwdTilingData);

    uint8_t* yGrad = (uint8_t*)AscendC::GmAlloc(yGradSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(sSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* xGrad = (uint8_t*)AscendC::GmAlloc(xGradSize);
    uint8_t* sGrad = (uint8_t*)AscendC::GmAlloc(sGradSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memset(yGrad, 0, yGradSize);
    memset(x, 0, xSize);
    memset(s, 0, sSize);
    memset(indices, 0, indicesSize);
    memset(xGrad, 0, xGradSize);
    memset(sGrad, 0, sGradSize);

    ScatterAddBwdTilingData* tilingData = reinterpret_cast<ScatterAddBwdTilingData*>(tiling);
    tilingData->rowsPerCore = kN / kBlockDim;
    tilingData->totalRows = kN;
    tilingData->hiddenState = kH;
    tilingData->alignHiddenState = kH;
    tilingData->usedCoreNum = kBlockDim;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (isBf16) {
        ICPU_SET_TILING_KEY(0);
        ICPU_RUN_KF(scatter_add_bwd, kBlockDim, yGrad, x, s, indices, xGrad, sGrad, workspace, (uint8_t*)(tilingData));
    } else {
        ICPU_SET_TILING_KEY(1);
        ICPU_RUN_KF(scatter_add_bwd, kBlockDim, yGrad, x, s, indices, xGrad, sGrad, workspace, (uint8_t*)(tilingData));
    }

    AscendC::GmFree(yGrad);
    AscendC::GmFree(x);
    AscendC::GmFree(s);
    AscendC::GmFree(indices);
    AscendC::GmFree(xGrad);
    AscendC::GmFree(sGrad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(scatter_add_bwd_test, test_case_bf16) { RunKernel(true); }

TEST_F(scatter_add_bwd_test, test_case_fp16) { RunKernel(false); }
