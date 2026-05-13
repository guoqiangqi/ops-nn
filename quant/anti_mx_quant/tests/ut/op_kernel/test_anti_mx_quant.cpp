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

    // Fill x with a small FP8 value (0x3C is a valid fp8_e4m3fn value)
    memset(x, 0x3C, xSize);

    // Fill scale: 16 valid bytes per row, 16 padding bytes per row
    memset(mxScale, 0, scaleSize);
    for (int row = 0; row < 2; row++) {
        for (int i = 0; i < 16; i++) {
            mxScale[row * 32 + i] = 0x3F;  // FP8_E8M0 scale
        }
    }

    // Zero-initialize output
    memset(y, 0, ySize);

    // Construct tiling data for [2, 512] shape, single core
    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 65536;
    tilingData->dstType = 0;
    tilingData->totalCoreNum = 1;
    tilingData->usedCoreNum = 1;
    tilingData->rowTileNum = 1;
    tilingData->colTileNum = 1;
    tilingData->rowNum = 2;
    tilingData->colNum = 512;
    tilingData->colNormalBlockNum = 1;
    tilingData->colTailLen = 0;
    tilingData->rowNormalBlockNum = 1;
    tilingData->rowTailLen = 0;
    tilingData->maxUbBlockNum = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);

    uint32_t blockDim = 1;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    // Verify output is not all zeros
    float* yFp32 = reinterpret_cast<float*>(y);
    bool hasNonZero = false;
    for (size_t i = 0; i < 2 * 512; i++) {
        if (yFp32[i] != 0.0f) {
            hasNonZero = true;
            break;
        }
    }
    EXPECT_TRUE(hasNonZero) << "Output should not be all zeros";

    // Print first 8 values for debugging
    cout << "First 8 output values: ";
    for (size_t i = 0; i < 8; i++) {
        cout << yFp32[i] << " ";
    }
    cout << endl;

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

    // Fill x with varied FP8 values
    for (size_t i = 0; i < rowNum * colNum; i++) {
        x[i] = static_cast<uint8_t>((i % 16) + 0x30);  // varied values
    }

    // Fill scale
    memset(mxScale, 0, scaleSize);
    int64_t scaleColNum = ((colNum + 31) / 32 + 1) / 2 * 2;  // CeilDiv(CeilDiv(colNum, 32), 2) * 2
    int64_t scaleBytesPerRow = scaleColNum * 2;
    int64_t validScaleNum = ((colNum + 511) / 512) * 16;
    for (int row = 0; row < rowNum; row++) {
        for (int i = 0; i < validScaleNum; i++) {
            mxScale[row * scaleBytesPerRow + i] = 0x40;  // scale = 2.0
        }
    }

    memset(y, 0, ySize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 65536;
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

    // Verify output is not all zeros
    float* yFp32 = reinterpret_cast<float*>(y);
    bool hasNonZero = false;
    for (size_t i = 0; i < static_cast<size_t>(rowNum * colNum); i++) {
        if (yFp32[i] != 0.0f) {
            hasNonZero = true;
            break;
        }
    }
    EXPECT_TRUE(hasNonZero) << "Output with tail blocks should not be all zeros";

    // Verify tail region (last 88 elements of each row) also has valid data
    for (int row = 0; row < rowNum; row++) {
        size_t tailIdx = static_cast<size_t>(row * colNum + 512);
        bool tailHasNonZero = false;
        for (size_t i = 0; i < static_cast<size_t>(colTailLen); i++) {
            if (yFp32[tailIdx + i] != 0.0f) {
                tailHasNonZero = true;
                break;
            }
        }
        EXPECT_TRUE(tailHasNonZero) << "Tail region of row " << row << " should not be all zeros";
    }

    cout << "Tail test passed, first 8 values: ";
    for (size_t i = 0; i < 8; i++) {
        cout << yFp32[i] << " ";
    }
    cout << endl;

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

    memset(x, 0x38, xSize);
    memset(mxScale, 0, scaleSize);
    for (int row = 0; row < rowNum; row++) {
        for (int i = 0; i < 16; i++) {
            mxScale[row * 32 + i] = 0x3F;
        }
    }
    memset(y, 0, ySize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = 65536;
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

    float* yFp32 = reinterpret_cast<float*>(y);
    bool hasNonZero = false;
    for (size_t i = 0; i < static_cast<size_t>(rowNum * colNum); i++) {
        if (yFp32[i] != 0.0f) {
            hasNonZero = true;
            break;
        }
    }
    EXPECT_TRUE(hasNonZero) << "Multi-core output should not be all zeros";

    cout << "Multi-core test passed, first 8 values: ";
    for (size_t i = 0; i < 8; i++) {
        cout << yFp32[i] << " ";
    }
    cout << endl;

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
