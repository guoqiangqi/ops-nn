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
#include "../../../op_kernel/arch35/swiglu_mx_quant_with_dual_axis_tilingdata.h"

using namespace std;

extern "C" __global__ __aicore__ void swiglu_mx_quant_with_dual_axis(
    GM_ADDR x, GM_ADDR group_index,
    GM_ADDR y1, GM_ADDR mx_scale1,
    GM_ADDR y2, GM_ADDR mx_scale2,
    GM_ADDR workspace, GM_ADDR tiling);

class SwigluMxQuantWithDualAxisKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SwigluMxQuantWithDualAxisKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SwigluMxQuantWithDualAxisKernelTest TearDown" << endl;
    }
};

static void RunKernelTest(size_t batchSize, size_t seqLen, size_t hiddenDim,
                          int64_t activateLeft, int64_t dstType, int64_t scaleAlg,
                          uint64_t tilingKey, uint64_t blockDim)
{
    size_t inputSize = batchSize * seqLen * hiddenDim * 2 * sizeof(uint16_t);
    size_t outputY1Size = batchSize * seqLen * hiddenDim * sizeof(uint8_t);
    size_t outputY2Size = batchSize * seqLen * hiddenDim * sizeof(uint8_t);
    size_t scale1Size = batchSize * ((hiddenDim + 63) / 64) * 2 * sizeof(uint8_t);
    size_t scale2Size = ((batchSize + 63) / 64) * hiddenDim * 2 * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(SwigluMxQuantWithDualAxisTilingData);
    size_t workspaceSize = 32;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(outputY1Size);
    uint8_t* mx_scale1 = (uint8_t*)AscendC::GmAlloc(scale1Size);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(outputY2Size);
    uint8_t* mx_scale2 = (uint8_t*)AscendC::GmAlloc(scale2Size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SwigluMxQuantWithDualAxisTilingData* tilingData = reinterpret_cast<SwigluMxQuantWithDualAxisTilingData*>(tiling);
    tilingData->usedCoreNum = blockDim;
    tilingData->dstType = dstType;
    tilingData->activateLeft = activateLeft;
    tilingData->dimM = batchSize;
    tilingData->dimN = hiddenDim;
    tilingData->numGroups = 1;
    tilingData->blockW = 256;
    tilingData->splitBlockH = 64;
    tilingData->dimNBlockNum = (hiddenDim + 255) / 256;
    tilingData->dimNTail = hiddenDim % 256 == 0 ? 256 : hiddenDim % 256;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(swiglu_mx_quant_with_dual_axis, blockDim, x, nullptr, y1, mx_scale1, y2, mx_scale2, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y1);
    AscendC::GmFree(mx_scale1);
    AscendC::GmFree(y2);
    AscendC::GmFree(mx_scale2);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_fp16_to_fp8_e4m3)
{
    size_t batchSize = 8;
    size_t seqLen = 128;
    size_t hiddenDim = 4096;
    int64_t activateLeft = 1;
    int64_t dstType = 36;
    int64_t scaleAlg = 0;
    uint64_t tilingKey = 1000;
    uint32_t blockDim = 24;
    RunKernelTest(batchSize, seqLen, hiddenDim, activateLeft, dstType, scaleAlg, tilingKey, blockDim);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_bf16_to_fp8_e5m2)
{
    size_t batchSize = 4;
    size_t seqLen = 64;
    size_t hiddenDim = 1024;
    int64_t activateLeft = 1;
    int64_t dstType = 35;
    int64_t scaleAlg = 0;
    uint64_t tilingKey = 1001;
    uint32_t blockDim = 12;
    RunKernelTest(batchSize, seqLen, hiddenDim, activateLeft, dstType, scaleAlg, tilingKey, blockDim);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_activate_left_false)
{
    size_t batchSize = 4;
    size_t seqLen = 128;
    size_t hiddenDim = 2048;
    int64_t activateLeft = 0;
    int64_t dstType = 36;
    int64_t scaleAlg = 0;
    uint64_t tilingKey = 1002;
    uint32_t blockDim = 16;
    RunKernelTest(batchSize, seqLen, hiddenDim, activateLeft, dstType, scaleAlg, tilingKey, blockDim);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_small_shape)
{
    size_t batchSize = 1;
    size_t seqLen = 1;
    size_t hiddenDim = 64;
    int64_t activateLeft = 1;
    int64_t dstType = 36;
    int64_t scaleAlg = 0;
    uint64_t tilingKey = 1003;
    uint32_t blockDim = 1;
    RunKernelTest(batchSize, seqLen, hiddenDim, activateLeft, dstType, scaleAlg, tilingKey, blockDim);
}