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

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/arch35/swiglu_mx_quant_with_dual_axis_tilingdata.h"
#include "../../../op_kernel/arch35/swiglu_mx_quant_with_dual_axis_tiling_key.h"
#include "../../../op_kernel/swiglu_mx_quant_with_dual_axis_apt.cpp"
#endif

using namespace std;
using namespace SwigluMxQuantWithDualAxisOp;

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

template<uint64_t mode, uint64_t roundMode, uint64_t scaleAlg, uint64_t isGroupIdx>
static void RunKernelTest(size_t batchSize, size_t hiddenDim, int64_t activateLeft, int64_t dstType, uint64_t blockDim)
{
    size_t inputSize = batchSize * hiddenDim * 2 * sizeof(uint16_t);
    size_t outputY1Size = batchSize * hiddenDim * sizeof(uint8_t);
    size_t outputY2Size = batchSize * hiddenDim * sizeof(uint8_t);
    size_t scale1Size = batchSize * ((hiddenDim + 63) / 64) * 2 * sizeof(uint8_t);
    size_t scale2Size = ((batchSize  / 64) + 1)* hiddenDim * 2 * sizeof(uint8_t);
    size_t groupIndexSize = sizeof(int64_t);
    size_t tilingDataSize = sizeof(SwigluMxQuantWithDualAxisTilingData);
    size_t workspaceSize = 32;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(outputY1Size);
    uint8_t* mx_scale1 = (uint8_t*)AscendC::GmAlloc(scale1Size);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(outputY2Size);
    uint8_t* mx_scale2 = (uint8_t*)AscendC::GmAlloc(scale2Size);
    uint8_t* group_index = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    int64_t* groupIndexData = reinterpret_cast<int64_t*>(group_index);
    *groupIndexData = static_cast<int64_t>(batchSize);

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

    auto kernel_wrapper = [](GM_ADDR x, GM_ADDR group_index, GM_ADDR y1, GM_ADDR mx_scale1,
                              GM_ADDR y2, GM_ADDR mx_scale2, GM_ADDR workspace, GM_ADDR tiling) {
        ::swiglu_mx_quant_with_dual_axis<mode, roundMode, scaleAlg, isGroupIdx>(
            x, group_index, y1, mx_scale1, y2, mx_scale2, workspace, tiling);
    };

    ICPU_RUN_KF(kernel_wrapper, blockDim, x, group_index, y1, mx_scale1, y2, mx_scale2, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y1);
    AscendC::GmFree(mx_scale1);
    AscendC::GmFree(y2);
    AscendC::GmFree(mx_scale2);
    AscendC::GmFree(group_index);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_bf16_to_fp8_e4m3)
{
    RunKernelTest<TPL_MODE_ROTATE, TPL_RINT, TPL_SCALE_ALG_0, TPL_GROUP_INDEX>(
        64, 256, 1, 36, 2);
}

TEST_F(SwigluMxQuantWithDualAxisKernelTest, test_swiglu_mx_quant_with_dual_axis_bf16_to_fp8_e5m2)
{
    RunKernelTest<TPL_MODE_BLOCK, TPL_RINT, TPL_SCALE_ALG_0, TPL_GROUP_INDEX>(
        128, 512, 1, 35, 64);
}

