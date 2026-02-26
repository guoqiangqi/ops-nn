/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/pixel_shuffle.cpp"
#include "../../../op_kernel/pixel_shuffle_tiling_data.h"
#include <cstdint>

using namespace std;

class pixel_shuffle_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "pixel_shuffle_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "pixel_shuffle_test TearDown\n" << endl;
    }
};

TEST_F(pixel_shuffle_test, test_case_0)
{
    // 以N=1, C=4, H=2, W=2, r=2为例
    size_t xByteSize = 1 * 4 * 2 * 2 * sizeof(float);
    size_t yByteSize = 1 * 1 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(PixelShuffleTilingData);
    uint32_t blockDim = 1;

    float* x = (float*)AscendC::GmAlloc(xByteSize);
    float* y = (float*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    // 填充输入数据 0~15
    for (int i = 0; i < 16; ++i) x[i] = static_cast<float>(i);
    for (int i = 0; i < 16; ++i) y[i] = 0.0f;

    PixelShuffleTilingData* tilingDatafromBin = reinterpret_cast<PixelShuffleTilingData*>(tiling);
    tilingDatafromBin->N = 1;
    tilingDatafromBin->C_in = 4;
    tilingDatafromBin->H = 2;
    tilingDatafromBin->W = 2;
    tilingDatafromBin->r = 2;
    tilingDatafromBin->totalLength = 16;
    tilingDatafromBin->tileNum = 1;

    auto PixelShuffleKernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::pixel_shuffle<0>(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(PixelShuffleKernel,
        blockDim,
        (GM_ADDR)x,
        (GM_ADDR)y,
        (GM_ADDR)workspace,
        (GM_ADDR)(tilingDatafromBin));

    // 打印输出，便于调试
    for (int i = 0; i < 16; ++i) {
        printf("y[%d]=%.1f\n", i, y[i]);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(pixel_shuffle_test, test_case_1)
{
    // N=1, C=8, H=1, W=2, r=2 -> input elems = 16, output elems = 16
    size_t xByteSize = 1 * 8 * 1 * 2 * sizeof(float);
    size_t yByteSize = 1 * 2 * 2 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(PixelShuffleTilingData);
    uint32_t blockDim = 1;

    float* x = (float*)AscendC::GmAlloc(xByteSize);
    float* y = (float*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (int i = 0; i < 16; ++i) x[i] = static_cast<float>(i + 100); // 不同数据区分样例
    for (int i = 0; i < 16; ++i) y[i] = 0.0f;

    PixelShuffleTilingData* tilingDatafromBin = reinterpret_cast<PixelShuffleTilingData*>(tiling);
    tilingDatafromBin->N = 1;
    tilingDatafromBin->C_in = 8;
    tilingDatafromBin->H = 1;
    tilingDatafromBin->W = 2;
    tilingDatafromBin->r = 2;
    tilingDatafromBin->totalLength = 16;
    tilingDatafromBin->tileNum = 1;

    auto PixelShuffleKernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::pixel_shuffle<0>(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(PixelShuffleKernel,
        blockDim,
        (GM_ADDR)x,
        (GM_ADDR)y,
        (GM_ADDR)workspace,
        (GM_ADDR)(tilingDatafromBin));

    for (int i = 0; i < 16; ++i) {
        printf("case1 y[%d]=%.1f\n", i, y[i]);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(pixel_shuffle_test, test_case_2)
{
    // N=2, C_in=18, H=1, W=1, r=3 -> input elems = 36, output elems = 36
    size_t x_elems = 2 * 18 * 1 * 1;
    size_t xByteSize = x_elems * sizeof(float);
    size_t yByteSize = x_elems * sizeof(float);
    size_t tiling_data_size = sizeof(PixelShuffleTilingData);
    uint32_t blockDim = 1;

    float* x = (float*)AscendC::GmAlloc(xByteSize);
    float* y = (float*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (int i = 0; i < (int)x_elems; ++i) x[i] = static_cast<float>(i + 200);
    for (int i = 0; i < (int)x_elems; ++i) y[i] = 0.0f;

    PixelShuffleTilingData* tilingDatafromBin = reinterpret_cast<PixelShuffleTilingData*>(tiling);
    tilingDatafromBin->N = 2;
    tilingDatafromBin->C_in = 18;
    tilingDatafromBin->H = 1;
    tilingDatafromBin->W = 1;
    tilingDatafromBin->r = 3;
    tilingDatafromBin->totalLength = x_elems;
    tilingDatafromBin->tileNum = 1;

    auto PixelShuffleKernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::pixel_shuffle<0>(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(PixelShuffleKernel,
        blockDim,
        (GM_ADDR)x,
        (GM_ADDR)y,
        (GM_ADDR)workspace,
        (GM_ADDR)(tilingDatafromBin));

    for (int i = 0; i < (int)x_elems; ++i) {
        printf("case2 y[%d]=%.1f\n", i, y[i]);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}