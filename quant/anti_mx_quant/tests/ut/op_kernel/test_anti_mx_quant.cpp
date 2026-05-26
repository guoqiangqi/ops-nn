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
 * \file test_anti_mx_quant.cpp
 * \brief Kernel UT for AntiMxQuant operator.
 * \details Tests FP8_E4M3FN -> FP32 tail-axis dequantization path.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <cstring>
#include <cstdint>
#include "tikicpulib.h"
#include "../../../op_kernel/anti_mx_quant.cpp"

using namespace std;

extern "C" __global__ __aicore__ void anti_mx_quant(
    GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class anti_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "anti_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "anti_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_basic)
{
    // Shape: [2, 512], FP8 input -> FP32 output
    size_t xSize = 2 * 512 * sizeof(uint8_t);      // 1024 bytes
    size_t scaleSize = 2 * 32 * sizeof(uint8_t);   // 64 bytes (16 valid + 16 pad per row)
    size_t ySize = 2 * 512 * sizeof(float);        // 4096 bytes
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    // Construct tiling data for [2, 512] shape, single core
    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 253952;
    tilingData->dstType = 0;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->rowNum = 2;
    tilingData->colNum = 512;
    tilingData->colNormalBlockNum = 1;
    tilingData->colTailLen = 512;
    tilingData->rowNormalBlockNum = 1;
    tilingData->rowTailLen = 2;
    tilingData->maxUbBlockNum = 800;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);

    uint32_t blockDim = 1;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test with tail blocks: shape [3, 600] -> colNum=600, colTailLen=88 (600-512=88)
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_with_tail)
{
    int64_t rowNum = 3;
    int64_t colNum = 600;
    int64_t colNormalBlockNum = 1;  // 512 elements per normal block
    int64_t colTailLen = 88;        // 600 - 512 = 88

    size_t xSize = rowNum * colNum * sizeof(uint8_t);
    size_t scaleSize = rowNum * 32 * sizeof(uint8_t);  // ceil(600/32)=19 -> scaleColNum=20 -> 40 bytes/row
    size_t ySize = rowNum * colNum * sizeof(float);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 253952;
    tilingData->dstType = 0;
    tilingData->totalCoreNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->rowNum = rowNum;
    tilingData->colNum = colNum;
    tilingData->colNormalBlockNum = colNormalBlockNum;
    tilingData->colTailLen = colTailLen;
    tilingData->rowNormalBlockNum = rowNum;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 2;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);

    uint32_t blockDim = 1;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test multi-core: 2 cores, shape [4, 512]
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_multicore)
{
    int64_t rowNum = 4;
    int64_t colNum = 512;
    int64_t rowNormalBlockNum = 2;  // 2 rows per core
    int64_t usedCoreNum = 2;

    size_t xSize = rowNum * colNum * sizeof(uint8_t);
    size_t scaleSize = rowNum * 32 * sizeof(uint8_t);
    size_t ySize = rowNum * colNum * sizeof(float);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 253952;
    tilingData->dstType = 0;
    tilingData->totalCoreNum = usedCoreNum;
    tilingData->usedCoreNum = usedCoreNum;
    tilingData->rowTileNum = usedCoreNum;
    tilingData->colTileNum = 1;
    tilingData->rowNum = rowNum;
    tilingData->colNum = colNum;
    tilingData->colNormalBlockNum = 1;
    tilingData->colTailLen = 0;
    tilingData->rowNormalBlockNum = rowNormalBlockNum;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 2;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);

    uint32_t blockDim = usedCoreNum;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
