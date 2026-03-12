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
 * \file test_dynamic_mx_quant.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/dynamic_mx_quant.cpp"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void dynamic_mx_quant(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling);

class dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "dynamic_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "dynamic_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(dynamic_mx_quant_test, test_fp16_fp4e2m1_tail_axis)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputY = 128 * 256 * sizeof(uint8_t) / 2;
    size_t outputScale = 128 * 4 * 2 * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 128;
    tilingDatafromBin->tailBlockFactor = 0;
    tilingDatafromBin->ubDim = 2;
    tilingDatafromBin->uo = 2;
    tilingDatafromBin->ubFactor = 16384;
    tilingDatafromBin->tailUbFactor = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 40;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->blockSizeNumInAxis = 8;
    tilingDatafromBin->tailBlockSize = 0;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->isTailAxis = 1;
    tilingDatafromBin->preAxisSize = 128;
    tilingDatafromBin->postAxisSize = 256;
    tilingDatafromBin->mxScaleSize = 1024;
    tilingDatafromBin->tilingKey = 1000;
    tilingDatafromBin->ubFactorDim0TailAxis = 0;
    tilingDatafromBin->ubFactorDim1TailAxis = 0;
    tilingDatafromBin->blockFactorDim0TailAxis = 0;
    tilingDatafromBin->blockFactorDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim0TailAxis = 0;
    tilingDatafromBin->tailBlockCountDim1TailAxis = 0;
    tilingDatafromBin->tailCoreStartIdxDim0TailAxis = 0;
    tilingDatafromBin->cutNumberForDim1TailAxis = 0;
    tilingDatafromBin->inputShapeDim1TailAxis = 0;
    tilingDatafromBin->tailUbFactorDim0TailAxis = 0;
    tilingDatafromBin->isSplitDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim1ForSplitDim1 = 0;
    tilingDatafromBin->tailLoopBlockTailCoreDim1ForSplitDim1 = 0;
    tilingDatafromBin->dim1EachCoreForSplitDim1 = 0;
    tilingDatafromBin->dstTypeMax = 6.0;

    ICPU_SET_TILING_KEY(1000);

    auto dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workspace, tiling);
    };
    ICPU_RUN_KF(dynamic_mx_quant_kernel, blockDim, x, y, mxScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_mx_quant_test, test_bf16_fp4e2m1_tail_axis)
{
    size_t inputXSize = 128 * 256 * sizeof(bfloat16_t);
    size_t outputY = 128 * 256 * sizeof(uint8_t) / 2;
    size_t outputScale = 128 * 4 * 2 * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 128;
    tilingDatafromBin->tailBlockFactor = 0;
    tilingDatafromBin->ubDim = 2;
    tilingDatafromBin->uo = 2;
    tilingDatafromBin->ubFactor = 16384;
    tilingDatafromBin->tailUbFactor = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 40;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->blockSizeNumInAxis = 8;
    tilingDatafromBin->tailBlockSize = 0;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->isTailAxis = 1;
    tilingDatafromBin->preAxisSize = 128;
    tilingDatafromBin->postAxisSize = 256;
    tilingDatafromBin->mxScaleSize = 1024;
    tilingDatafromBin->tilingKey = 2000;
    tilingDatafromBin->ubFactorDim0TailAxis = 0;
    tilingDatafromBin->ubFactorDim1TailAxis = 0;
    tilingDatafromBin->blockFactorDim0TailAxis = 0;
    tilingDatafromBin->blockFactorDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim0TailAxis = 0;
    tilingDatafromBin->tailBlockCountDim1TailAxis = 0;
    tilingDatafromBin->tailCoreStartIdxDim0TailAxis = 0;
    tilingDatafromBin->cutNumberForDim1TailAxis = 0;
    tilingDatafromBin->inputShapeDim1TailAxis = 0;
    tilingDatafromBin->tailUbFactorDim0TailAxis = 0;
    tilingDatafromBin->isSplitDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim1ForSplitDim1 = 0;
    tilingDatafromBin->tailLoopBlockTailCoreDim1ForSplitDim1 = 0;
    tilingDatafromBin->dim1EachCoreForSplitDim1 = 0;
    tilingDatafromBin->dstTypeMax = 6.0;

    ICPU_SET_TILING_KEY(2000);

    auto dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workspace, tiling);
    };
    ICPU_RUN_KF(dynamic_mx_quant_kernel, blockDim, x, y, mxScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_mx_quant_test, test_fp16_fp8e4m3fn_tail_axis)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputY = 128 * 256 * sizeof(uint8_t);
    size_t outputScale = 128 * 4 * 2 * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 128;
    tilingDatafromBin->tailBlockFactor = 0;
    tilingDatafromBin->ubDim = 2;
    tilingDatafromBin->uo = 2;
    tilingDatafromBin->ubFactor = 16384;
    tilingDatafromBin->tailUbFactor = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 36;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->blockSizeNumInAxis = 8;
    tilingDatafromBin->tailBlockSize = 0;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->isTailAxis = 1;
    tilingDatafromBin->preAxisSize = 128;
    tilingDatafromBin->postAxisSize = 256;
    tilingDatafromBin->mxScaleSize = 1024;
    tilingDatafromBin->tilingKey = 1200;
    tilingDatafromBin->ubFactorDim0TailAxis = 0;
    tilingDatafromBin->ubFactorDim1TailAxis = 0;
    tilingDatafromBin->blockFactorDim0TailAxis = 0;
    tilingDatafromBin->blockFactorDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim0TailAxis = 0;
    tilingDatafromBin->tailBlockCountDim1TailAxis = 0;
    tilingDatafromBin->tailCoreStartIdxDim0TailAxis = 0;
    tilingDatafromBin->cutNumberForDim1TailAxis = 0;
    tilingDatafromBin->inputShapeDim1TailAxis = 0;
    tilingDatafromBin->tailUbFactorDim0TailAxis = 0;
    tilingDatafromBin->isSplitDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim1ForSplitDim1 = 0;
    tilingDatafromBin->tailLoopBlockTailCoreDim1ForSplitDim1 = 0;
    tilingDatafromBin->dim1EachCoreForSplitDim1 = 0;
    tilingDatafromBin->dstTypeMax = 448.0;

    ICPU_SET_TILING_KEY(1200);

    auto dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workspace, tiling);
    };
    ICPU_RUN_KF(dynamic_mx_quant_kernel, blockDim, x, y, mxScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_mx_quant_test, test_fp16_fp8e5m2_tail_axis)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputY = 128 * 256 * sizeof(uint8_t);
    size_t outputScale = 128 * 4 * 2 * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 128;
    tilingDatafromBin->tailBlockFactor = 0;
    tilingDatafromBin->ubDim = 2;
    tilingDatafromBin->uo = 2;
    tilingDatafromBin->ubFactor = 16384;
    tilingDatafromBin->tailUbFactor = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 35;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->blockSizeNumInAxis = 8;
    tilingDatafromBin->tailBlockSize = 0;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->isTailAxis = 1;
    tilingDatafromBin->preAxisSize = 128;
    tilingDatafromBin->postAxisSize = 256;
    tilingDatafromBin->mxScaleSize = 1024;
    tilingDatafromBin->tilingKey = 1300;
    tilingDatafromBin->ubFactorDim0TailAxis = 0;
    tilingDatafromBin->ubFactorDim1TailAxis = 0;
    tilingDatafromBin->blockFactorDim0TailAxis = 0;
    tilingDatafromBin->blockFactorDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim0TailAxis = 0;
    tilingDatafromBin->tailBlockCountDim1TailAxis = 0;
    tilingDatafromBin->tailCoreStartIdxDim0TailAxis = 0;
    tilingDatafromBin->cutNumberForDim1TailAxis = 0;
    tilingDatafromBin->inputShapeDim1TailAxis = 0;
    tilingDatafromBin->tailUbFactorDim0TailAxis = 0;
    tilingDatafromBin->isSplitDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim1ForSplitDim1 = 0;
    tilingDatafromBin->tailLoopBlockTailCoreDim1ForSplitDim1 = 0;
    tilingDatafromBin->dim1EachCoreForSplitDim1 = 0;
    tilingDatafromBin->dstTypeMax = 57344.0;

    ICPU_SET_TILING_KEY(1300);

    auto dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workspace, tiling);
    };
    ICPU_RUN_KF(dynamic_mx_quant_kernel, blockDim, x, y, mxScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_mx_quant_test, test_fp16_fp4e2m1_not_tail_axis)
{
    size_t inputXSize = 128 * 256 * sizeof(half);
    size_t outputY = 128 * 256 * sizeof(uint8_t) / 2;
    size_t outputScale = 128 * 2 * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(DynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<DynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 64;
    tilingDatafromBin->tailBlockFactor = 0;
    tilingDatafromBin->ubDim = 2;
    tilingDatafromBin->uo = 2;
    tilingDatafromBin->ubFactor = 8192;
    tilingDatafromBin->tailUbFactor = 0;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->dstType = 40;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->blockSizeNumInAxis = 8;
    tilingDatafromBin->tailBlockSize = 0;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->isTailAxis = 0;
    tilingDatafromBin->preAxisSize = 128;
    tilingDatafromBin->postAxisSize = 256;
    tilingDatafromBin->mxScaleSize = 256;
    tilingDatafromBin->tilingKey = 1010;
    tilingDatafromBin->ubFactorDim0TailAxis = 0;
    tilingDatafromBin->ubFactorDim1TailAxis = 0;
    tilingDatafromBin->blockFactorDim0TailAxis = 0;
    tilingDatafromBin->blockFactorDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim0TailAxis = 0;
    tilingDatafromBin->tailBlockCountDim1TailAxis = 0;
    tilingDatafromBin->tailCoreStartIdxDim0TailAxis = 0;
    tilingDatafromBin->cutNumberForDim1TailAxis = 0;
    tilingDatafromBin->inputShapeDim1TailAxis = 0;
    tilingDatafromBin->tailUbFactorDim0TailAxis = 0;
    tilingDatafromBin->isSplitDim1TailAxis = 0;
    tilingDatafromBin->tailBlockFactorDim1ForSplitDim1 = 0;
    tilingDatafromBin->tailLoopBlockTailCoreDim1ForSplitDim1 = 0;
    tilingDatafromBin->dim1EachCoreForSplitDim1 = 0;
    tilingDatafromBin->dstTypeMax = 6.0;

    ICPU_SET_TILING_KEY(1010);

    auto dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling) {
        ::dynamic_mx_quant(x, y, mxScale, workspace, tiling);
    };
    ICPU_RUN_KF(dynamic_mx_quant_kernel, blockDim, x, y, mxScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}