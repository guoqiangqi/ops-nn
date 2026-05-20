/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
6 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
7 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
8 * See LICENSE in the root of the software repository for the full text of the License.
9:  */

/*!
 * \file test_fake_quant_with_min_max_args.cpp
 * \brief CPU-side mock invocation of the FakeQuantWithMinMaxArgs regbase kernel.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/fake_quant_with_min_max_args.cpp"

using namespace std;

extern "C" __global__ __aicore__ void fake_quant_with_min_max_args(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class FakeQuantWithMinMaxArgsTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "FakeQuantWithMinMaxArgsTest SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "FakeQuantWithMinMaxArgsTest TearDown\n" << endl;
    }
};

 static void FillTiling(FakeQuantWithMinMaxArgsTilingData* tilingDatafromBin, int64_t totalLen, int64_t numCore)
{
    tilingDatafromBin->totalLen = totalLen;
    tilingDatafromBin->numCore = numCore;
    tilingDatafromBin->blockFactor = totalLen / numCore;
    tilingDatafromBin->blockTailFactor = totalLen - tilingDatafromBin->blockFactor * (numCore - 1);
    tilingDatafromBin->baseLen = 8192;
    tilingDatafromBin->nudgedMin = -6.0f;
    tilingDatafromBin->nudgedMax = 6.0f;
    tilingDatafromBin->scale = 12.0f / 255.0f;
    tilingDatafromBin->scaleInv = 255.0f / 12.0f;
    tilingDatafromBin->quantZero = 128.0f;
}

 TEST_F(FakeQuantWithMinMaxArgsTest, test_case_fp32_default)
{
    int64_t totalLen = 1024 * 256;
    uint32_t blockDim = 2;
    size_t inputXSize = totalLen * sizeof(float);
    size_t outputYSize = totalLen * sizeof(float);
    size_t tiling_data_size = sizeof(FakeQuantWithMinMaxArgsTilingData);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    FakeQuantWithMinMaxArgsTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantWithMinMaxArgsTilingData*>(tiling);
    FillTiling(tilingDatafromBin, totalLen, blockDim);
    ICPU_SET_TILING_KEY(0);
    auto kernel_lambda = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::fake_quant_with_min_max_args<0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_lambda, blockDim, x, y, workSpace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
}

TEST_F(FakeQuantWithMinMaxArgsTest, test_case_fp32_narrow_range)
{
    int64_t totalLen = 1024 * 256;
    uint32_t blockDim = 2;
    size_t inputXSize = totalLen * sizeof(float);
    size_t outputYSize = totalLen * sizeof(float);
    size_t tiling_data_size = sizeof(FakeQuantWithMinMaxArgsTilingData);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    FakeQuantWithMinMaxArgsTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantWithMinMaxArgsTilingData*>(tiling);
    FillTiling(tilingDatafromBin, totalLen, blockDim);
    tilingDatafromBin->nudgedMin = -6.0f + 12.0f / 255.0f;
    tilingDatafromBin->nudgedMax = 6.0f - 12.0f / 255.0f;
    tilingDatafromBin->scale = 12.0f / 254.0f;
    tilingDatafromBin->scaleInv = 254.0f / 12.0f;
    tilingDatafromBin->quantZero = 1.0f;
    ICPU_SET_TILING_KEY(0);
    auto kernel_lambda = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::fake_quant_with_min_max_args<0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_lambda, blockDim, x, y, workSpace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
}

TEST_F(FakeQuantWithMinMaxArgsTest, test_case_fp32_4bits)
{
    int64_t totalLen = 1024 * 256;
    uint32_t blockDim = 2;
    size_t inputXSize = totalLen * sizeof(float);
    size_t outputYSize = totalLen * sizeof(float);
    size_t tiling_data_size = sizeof(FakeQuantWithMinMaxArgsTilingData);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    FakeQuantWithMinMaxArgsTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantWithMinMaxArgsTilingData*>(tiling);
    FillTiling(tilingDatafromBin, totalLen, blockDim);
    tilingDatafromBin->nudgedMin = -1.0f;
    tilingDatafromBin->nudgedMax = 1.0f;
    tilingDatafromBin->scale = 2.0f / 15.0f;
    tilingDatafromBin->scaleInv = 15.0f / 2.0f;
    tilingDatafromBin->quantZero = 7.5f;
    ICPU_SET_TILING_KEY(0);
    auto kernel_lambda = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::fake_quant_with_min_max_args<0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_lambda, blockDim, x, y, workSpace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
}

TEST_F(FakeQuantWithMinMaxArgsTest, test_case_fp32_small_shape)
{
    int64_t totalLen = 128;
    uint32_t blockDim = 1;
    size_t inputXSize = totalLen * sizeof(float);
    size_t outputYSize = totalLen * sizeof(float);
    size_t tiling_data_size = sizeof(FakeQuantWithMinMaxArgsTilingData);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    FakeQuantWithMinMaxArgsTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantWithMinMaxArgsTilingData*>(tiling);
    FillTiling(tilingDatafromBin, totalLen, blockDim);
    ICPU_SET_TILING_KEY(0);
    auto kernel_lambda = [](GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
        ::fake_quant_with_min_max_args<0>(x, y, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel_lambda, blockDim, x, y, workSpace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
}