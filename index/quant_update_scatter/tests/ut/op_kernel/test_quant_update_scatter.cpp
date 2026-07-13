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
 * \file test_quant_update_scatter.cpp
 * \brief kernel UT for quant_update_scatter
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/quant_update_scatter_apt.cpp"
#include "../../../op_kernel/arch35/quant_update_scatter_struct.h"
#include "../../../op_kernel/arch35/quant_update_scatter_tpl_def.h"
#include <cstdint>

using namespace std;

// Template kernel declaration
extern "C" __global__ __aicore__ void quant_update_scatter(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR quant_scales, GM_ADDR quant_zero_points, GM_ADDR out,
    GM_ADDR workSpace, GM_ADDR tiling);

class quant_update_scatter_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "quant_update_scatter_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "quant_update_scatter_test TearDown\n" << endl; }
};

// SplitMode=LITTLE_ELE_LITTLE_QUANT, ZeroPointsType=NONE, DivMode=DIV, CastRoundMode=RINT
// var shape [2, 4, 8, 16], indices shape [2, 2], updates shape [2, 4, 8, 16]
TEST_F(quant_update_scatter_test, test_little_ele_little_quant_int8)
{
    int64_t varDim0 = 2;
    int64_t varDim1 = 4;
    int64_t varDim2 = 8;
    int64_t varDim3 = 16;
    int64_t varEleNums = varDim0 * varDim1 * varDim2 * varDim3; // 1024
    int64_t indicesEleNums = varDim0 * 2; // 4
    int64_t updatesEleNums = varEleNums;
    int64_t scalesEleNums = varDim0 * varDim3; // 32

    size_t varByteSize = varEleNums * sizeof(int8_t);
    size_t indicesByteSize = indicesEleNums * sizeof(int32_t);
    size_t updatesByteSize = updatesEleNums * sizeof(uint16_t); // BF16
    size_t scalesByteSize = scalesEleNums * sizeof(float);
    size_t zeroPointsByteSize = 0;
    size_t outByteSize = varEleNums * sizeof(int8_t);
    size_t tilingSize = sizeof(QuantUpdateScatterTilingData);
    size_t workSpaceSize = 32 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* quant_scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* quant_zero_points = nullptr;
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    QuantUpdateScatterTilingData tilingData = {};
    tilingData.set_coreNum(1);
    tilingData.set_eachCoreBsNum(2);
    tilingData.set_lastCoreBsNum(2);
    tilingData.set_srcBsStride(128);
    tilingData.set_dstBsStride(128);
    tilingData.set_indexElements(4);
    tilingData.set_varDim1(varDim1);
    tilingData.set_varDim2(varDim2);
    tilingData.set_varDim3(varDim3);
    tilingData.set_innerLoopEle(128);
    tilingData.set_innerLoopTimes(8);
    tilingData.set_innerLoopTail(0);
    tilingData.set_indicesShapeRank(2);
    tilingData.set_quantScalesElements(scalesEleNums);
    tilingData.set_quantZeroPointsElements(0);
    tilingData.set_innerLoopTimesLastCore(8);
    tilingData.set_innerLoopTailLastCore(0);
    tilingData.set_innerLoopFullRpt(0);
    tilingData.set_innerLoopFullRptLastCore(0);
    tilingData.set_innerLoopTailRpt(0);
    tilingData.set_innerLoopTailRptLastCore(0);
    tilingData.set_srcFirBsStride(128);
    tilingData.set_dstFirSecBsStride(128);
    tilingData.set_updateDim0(varDim0);
    tilingData.set_updateDim1(varDim1);
    tilingData.set_updateDim2(varDim2);
    tilingData.set_updateDim3(varDim3);
    tilingData.set_updateOriLastDim(16);
    tilingData.set_updateOriLastDimAlign(16);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quant_update_scatter, numBlocks, var, indices, updates, quant_scales, quant_zero_points, out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(quant_scales);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// SplitMode=LARGE_BATCH, ZeroPointsType=NONE, DivMode=DIV, CastRoundMode=RINT
// Larger batch: var shape [64, 4, 8, 16], indices shape [64, 2]
TEST_F(quant_update_scatter_test, test_large_batch_int8)
{
    int64_t varDim0 = 64;
    int64_t varDim1 = 4;
    int64_t varDim2 = 8;
    int64_t varDim3 = 16;
    int64_t varEleNums = varDim0 * varDim1 * varDim2 * varDim3; // 32768
    int64_t indicesEleNums = varDim0 * 2; // 128
    int64_t updatesEleNums = varEleNums;
    int64_t scalesEleNums = varDim0 * varDim3; // 1024

    size_t varByteSize = varEleNums * sizeof(int8_t);
    size_t indicesByteSize = indicesEleNums * sizeof(int32_t);
    size_t updatesByteSize = updatesEleNums * sizeof(uint16_t);
    size_t scalesByteSize = scalesEleNums * sizeof(float);
    size_t outByteSize = varEleNums * sizeof(int8_t);
    size_t tilingSize = sizeof(QuantUpdateScatterTilingData);
    size_t workSpaceSize = 64 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* quant_scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* quant_zero_points = nullptr;
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    QuantUpdateScatterTilingData tilingData = {};
    tilingData.set_coreNum(1);
    tilingData.set_eachCoreBsNum(64);
    tilingData.set_lastCoreBsNum(64);
    tilingData.set_srcBsStride(128);
    tilingData.set_dstBsStride(128);
    tilingData.set_indexElements(128);
    tilingData.set_varDim1(varDim1);
    tilingData.set_varDim2(varDim2);
    tilingData.set_varDim3(varDim3);
    tilingData.set_innerLoopEle(128);
    tilingData.set_innerLoopTimes(256);
    tilingData.set_innerLoopTail(0);
    tilingData.set_indicesShapeRank(2);
    tilingData.set_quantScalesElements(scalesEleNums);
    tilingData.set_quantZeroPointsElements(0);
    tilingData.set_innerLoopTimesLastCore(256);
    tilingData.set_innerLoopTailLastCore(0);
    tilingData.set_innerLoopFullRpt(0);
    tilingData.set_innerLoopFullRptLastCore(0);
    tilingData.set_innerLoopTailRpt(0);
    tilingData.set_innerLoopTailRptLastCore(0);
    tilingData.set_srcFirBsStride(128);
    tilingData.set_dstFirSecBsStride(128);
    tilingData.set_updateDim0(varDim0);
    tilingData.set_updateDim1(varDim1);
    tilingData.set_updateDim2(varDim2);
    tilingData.set_updateDim3(varDim3);
    tilingData.set_updateOriLastDim(16);
    tilingData.set_updateOriLastDimAlign(16);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quant_update_scatter, numBlocks, var, indices, updates, quant_scales, quant_zero_points, out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(quant_scales);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Var dtype HIFLOAT8, SplitMode=LITTLE_ELE_LITTLE_QUANT
// var shape [2, 3, 4], varEleNums=24
TEST_F(quant_update_scatter_test, test_hifloat8_var)
{
    int64_t varDim0 = 2;
    int64_t varDim1 = 3;
    int64_t varDim2 = 4;
    int64_t varDim3 = 4;
    int64_t varEleNums = varDim0 * varDim1 * varDim2 * varDim3; // 96
    int64_t indicesEleNums = varDim0 * 2; // 4
    int64_t updatesEleNums = varEleNums;
    int64_t scalesEleNums = varDim0 * varDim3; // 8

    size_t varByteSize = varEleNums * sizeof(int8_t); // HIFLOAT8 is 1 byte
    size_t indicesByteSize = indicesEleNums * sizeof(int32_t);
    size_t updatesByteSize = updatesEleNums * sizeof(uint16_t);
    size_t scalesByteSize = scalesEleNums * sizeof(float);
    size_t outByteSize = varEleNums * sizeof(int8_t);
    size_t tilingSize = sizeof(QuantUpdateScatterTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;
    uint32_t numBlocks = 1;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesByteSize);
    uint8_t* quant_scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* quant_zero_points = nullptr;
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, workSpaceSize);

    QuantUpdateScatterTilingData tilingData = {};
    tilingData.set_coreNum(1);
    tilingData.set_eachCoreBsNum(2);
    tilingData.set_lastCoreBsNum(2);
    tilingData.set_srcBsStride(48);
    tilingData.set_dstBsStride(48);
    tilingData.set_indexElements(4);
    tilingData.set_varDim1(varDim1);
    tilingData.set_varDim2(varDim2);
    tilingData.set_varDim3(varDim3);
    tilingData.set_innerLoopEle(48);
    tilingData.set_innerLoopTimes(2);
    tilingData.set_innerLoopTail(0);
    tilingData.set_indicesShapeRank(2);
    tilingData.set_quantScalesElements(scalesEleNums);
    tilingData.set_quantZeroPointsElements(0);
    tilingData.set_innerLoopTimesLastCore(2);
    tilingData.set_innerLoopTailLastCore(0);
    tilingData.set_innerLoopFullRpt(0);
    tilingData.set_innerLoopFullRptLastCore(0);
    tilingData.set_innerLoopTailRpt(0);
    tilingData.set_innerLoopTailRptLastCore(0);
    tilingData.set_srcFirBsStride(48);
    tilingData.set_dstFirSecBsStride(48);
    tilingData.set_updateDim0(varDim0);
    tilingData.set_updateDim1(varDim1);
    tilingData.set_updateDim2(varDim2);
    tilingData.set_updateDim3(varDim3);
    tilingData.set_updateOriLastDim(4);
    tilingData.set_updateOriLastDimAlign(4);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quant_update_scatter, numBlocks, var, indices, updates, quant_scales, quant_zero_points, out, workspace, tiling);

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(quant_scales);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}