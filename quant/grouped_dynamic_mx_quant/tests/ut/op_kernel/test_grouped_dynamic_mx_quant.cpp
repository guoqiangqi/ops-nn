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
 * \file test_grouped_dynamic_mx_quant.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/grouped_dynamic_mx_quant_tilingdata.h"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void grouped_dynamic_mx_quant(
    GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, GM_ADDR tiling);

class grouped_dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "grouped_dynamic_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "grouped_dynamic_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(grouped_dynamic_mx_quant_test, test_case_fp8_e5m2_scale_alg_0)
{
    size_t inputXSize = 32 * 128 * sizeof(half);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(0);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_fp8_e4m3fn_scale_alg_0)
{
    size_t inputXSize = 32 * 128 * sizeof(half);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(1);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<1>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_fp8_e5m2_scale_alg_1)
{
    size_t inputXSize = 32 * 128 * sizeof(half);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 1;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(0);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_fp8_e4m3fn_scale_alg_1)
{
    size_t inputXSize = 32 * 128 * sizeof(half);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 1;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(1);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<1>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_bf16_fp8_e5m2)
{
    size_t inputXSize = 32 * 128 * sizeof(bfloat16);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(0);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_bf16_fp8_e4m3fn)
{
    size_t inputXSize = 32 * 128 * sizeof(bfloat16);
    size_t groupIndexSize = 1 * sizeof(int32_t);
    size_t outputY = 32 * 128 * sizeof(int8_t);
    size_t outputScale = 2 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->preAxisSize = 32;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(1);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<1>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}

TEST_F(grouped_dynamic_mx_quant_test, test_case_multi_group)
{
    size_t inputXSize = 64 * 128 * sizeof(half);
    size_t groupIndexSize = 2 * sizeof(int32_t);
    size_t outputY = 64 * 128 * sizeof(int8_t);
    size_t outputScale = 4 * 128 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(GroupedDynamicMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(groupIndexSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputY);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(outputScale);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    int32_t* groupIndexData = reinterpret_cast<int32_t*>(groupIndex);
    groupIndexData[0] = 32;
    groupIndexData[1] = 64;

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    GroupedDynamicMxQuantTilingData* tilingDatafromBin =
        reinterpret_cast<GroupedDynamicMxQuantTilingData*>(tiling);

    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 2;
    tilingDatafromBin->blockFactor = 1;
    tilingDatafromBin->tailBlockFactor = 1;
    tilingDatafromBin->uo = 1;
    tilingDatafromBin->maxUbCol = 32;
    tilingDatafromBin->ubFactor = 128;
    tilingDatafromBin->tailUbFactor = 128;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->preAxisSize = 64;
    tilingDatafromBin->postAxisSize = 128;
    tilingDatafromBin->dstTypeMax = 0.0f;

    ICPU_SET_TILING_KEY(0);

    auto grouped_dynamic_mx_quant_kernel = [](GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale,
        GM_ADDR workSpace, GM_ADDR tiling) {
        ::grouped_dynamic_mx_quant<0>(x, groupIndex, y, mxScale, workSpace, tiling);
    };
    ICPU_RUN_KF(grouped_dynamic_mx_quant_kernel, blockDim, x, groupIndex, y, mxScale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}