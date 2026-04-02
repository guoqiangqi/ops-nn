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
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "rotate_quant_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void rotate_quant(
    GM_ADDR x, GM_ADDR rot, GM_ADDR y, GM_ADDR scale, GM_ADDR workSpace, GM_ADDR tiling);

class rotate_quant_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "rotate_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "rotate_quant_test TearDown\n" << endl;
    }
};

// BF16 + INT8, tiling key 0, dstType 0
TEST_F(rotate_quant_test, test_case_rotate_quant_bf16_int8)
{
    uint32_t M = 1;
    uint32_t N = 64;
    uint32_t K = 64;
    size_t inputByteSize = M * N * sizeof(uint16_t);  // BF16 = uint16_t
    size_t rotByteSize = K * K * sizeof(uint16_t);
    size_t outputByteSize = M * N * sizeof(int8_t);
    size_t scaleByteSize = M * sizeof(float);
    size_t workspaceByteSize = M * N * sizeof(float);
    size_t tiling_data_size = sizeof(RotateQuantTilingData);
    uint32_t blockDim = 24;

    uint8_t* x_input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* rot_input = (uint8_t*)AscendC::GmAlloc(rotByteSize);
    uint8_t* y_output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* scale_output = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceByteSize + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    RotateQuantTilingData* tilingDatafromBin = reinterpret_cast<RotateQuantTilingData*>(tiling);
    memset(tilingDatafromBin, 0, tiling_data_size);

    tilingDatafromBin->M = M;
    tilingDatafromBin->N = N;
    tilingDatafromBin->K = K;
    tilingDatafromBin->loopM = 1;
    tilingDatafromBin->dstType = 0;  // INT8
    tilingDatafromBin->stepLoop = 16;
    tilingDatafromBin->numBlocks = 1;
    tilingDatafromBin->aicCoreNum = 1;
    tilingDatafromBin->aivCoreNum = 2;
    tilingDatafromBin->multiRowNumHeadCore = 1;
    tilingDatafromBin->headCoreNum = 0;
    tilingDatafromBin->rowPerHeadCore = 1;
    tilingDatafromBin->rowPerCubeheadCore = 1;
    tilingDatafromBin->rowPerCubeTailCore = 1;
    tilingDatafromBin->rowPerVectorTailCore = 1;
    tilingDatafromBin->rowPerVectorLastCore = 0;
    tilingDatafromBin->lastUbRows = 1;
    tilingDatafromBin->ubSize = 196608;

    ICPU_SET_TILING_KEY(0);  // BF16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        rotate_quant, blockDim, x_input, rot_input, y_output, scale_output, workSpace,
        (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x_input);
    AscendC::GmFree(rot_input);
    AscendC::GmFree(y_output);
    AscendC::GmFree(scale_output);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

// BF16 + INT4, tiling key 0, dstType 1
TEST_F(rotate_quant_test, test_case_rotate_quant_bf16_int4)
{
    uint32_t M = 1;
    uint32_t N = 64;
    uint32_t K = 64;
    size_t inputByteSize = M * N * sizeof(uint16_t);
    size_t rotByteSize = K * K * sizeof(uint16_t);
    size_t outputByteSize = M * N * sizeof(int8_t);
    size_t scaleByteSize = M * sizeof(float);
    size_t workspaceByteSize = M * N * sizeof(float);
    size_t tiling_data_size = sizeof(RotateQuantTilingData);
    uint32_t blockDim = 24;

    uint8_t* x_input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* rot_input = (uint8_t*)AscendC::GmAlloc(rotByteSize);
    uint8_t* y_output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* scale_output = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceByteSize + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    RotateQuantTilingData* tilingDatafromBin = reinterpret_cast<RotateQuantTilingData*>(tiling);
    memset(tilingDatafromBin, 0, tiling_data_size);

    tilingDatafromBin->M = M;
    tilingDatafromBin->N = N;
    tilingDatafromBin->K = K;
    tilingDatafromBin->loopM = 1;
    tilingDatafromBin->dstType = 1;  // INT4
    tilingDatafromBin->stepLoop = 16;
    tilingDatafromBin->numBlocks = 1;
    tilingDatafromBin->aicCoreNum = 1;
    tilingDatafromBin->aivCoreNum = 2;
    tilingDatafromBin->multiRowNumHeadCore = 1;
    tilingDatafromBin->headCoreNum = 0;
    tilingDatafromBin->rowPerHeadCore = 1;
    tilingDatafromBin->rowPerCubeheadCore = 1;
    tilingDatafromBin->rowPerCubeTailCore = 1;
    tilingDatafromBin->rowPerVectorTailCore = 1;
    tilingDatafromBin->rowPerVectorLastCore = 0;
    tilingDatafromBin->lastUbRows = 1;
    tilingDatafromBin->ubSize = 196608;

    ICPU_SET_TILING_KEY(0);  // BF16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        rotate_quant, blockDim, x_input, rot_input, y_output, scale_output, workSpace,
        (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x_input);
    AscendC::GmFree(rot_input);
    AscendC::GmFree(y_output);
    AscendC::GmFree(scale_output);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

// FP16 + INT8, tiling key 1, dstType 0
TEST_F(rotate_quant_test, test_case_rotate_quant_fp16_int8)
{
    uint32_t M = 1;
    uint32_t N = 64;
    uint32_t K = 64;
    size_t inputByteSize = M * N * sizeof(uint16_t);
    size_t rotByteSize = K * K * sizeof(uint16_t);
    size_t outputByteSize = M * N * sizeof(int8_t);
    size_t scaleByteSize = M * sizeof(float);
    size_t workspaceByteSize = M * N * sizeof(float);
    size_t tiling_data_size = sizeof(RotateQuantTilingData);
    uint32_t blockDim = 24;

    uint8_t* x_input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* rot_input = (uint8_t*)AscendC::GmAlloc(rotByteSize);
    uint8_t* y_output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* scale_output = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceByteSize + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    RotateQuantTilingData* tilingDatafromBin = reinterpret_cast<RotateQuantTilingData*>(tiling);
    memset(tilingDatafromBin, 0, tiling_data_size);

    tilingDatafromBin->M = M;
    tilingDatafromBin->N = N;
    tilingDatafromBin->K = K;
    tilingDatafromBin->loopM = 1;
    tilingDatafromBin->dstType = 0;  // INT8
    tilingDatafromBin->stepLoop = 16;
    tilingDatafromBin->numBlocks = 1;
    tilingDatafromBin->aicCoreNum = 1;
    tilingDatafromBin->aivCoreNum = 2;
    tilingDatafromBin->multiRowNumHeadCore = 1;
    tilingDatafromBin->headCoreNum = 0;
    tilingDatafromBin->rowPerHeadCore = 1;
    tilingDatafromBin->rowPerCubeheadCore = 1;
    tilingDatafromBin->rowPerCubeTailCore = 1;
    tilingDatafromBin->rowPerVectorTailCore = 1;
    tilingDatafromBin->rowPerVectorLastCore = 0;
    tilingDatafromBin->lastUbRows = 1;
    tilingDatafromBin->ubSize = 196608;

    ICPU_SET_TILING_KEY(1);  // FP16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        rotate_quant, blockDim, x_input, rot_input, y_output, scale_output, workSpace,
        (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x_input);
    AscendC::GmFree(rot_input);
    AscendC::GmFree(y_output);
    AscendC::GmFree(scale_output);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

// FP16 + INT4, tiling key 1, dstType 1
TEST_F(rotate_quant_test, test_case_rotate_quant_fp16_int4)
{
    uint32_t M = 1;
    uint32_t N = 64;
    uint32_t K = 64;
    size_t inputByteSize = M * N * sizeof(uint16_t);
    size_t rotByteSize = K * K * sizeof(uint16_t);
    size_t outputByteSize = M * N * sizeof(int8_t);
    size_t scaleByteSize = M * sizeof(float);
    size_t workspaceByteSize = M * N * sizeof(float);
    size_t tiling_data_size = sizeof(RotateQuantTilingData);
    uint32_t blockDim = 24;

    uint8_t* x_input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* rot_input = (uint8_t*)AscendC::GmAlloc(rotByteSize);
    uint8_t* y_output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* scale_output = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceByteSize + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    RotateQuantTilingData* tilingDatafromBin = reinterpret_cast<RotateQuantTilingData*>(tiling);
    memset(tilingDatafromBin, 0, tiling_data_size);

    tilingDatafromBin->M = M;
    tilingDatafromBin->N = N;
    tilingDatafromBin->K = K;
    tilingDatafromBin->loopM = 1;
    tilingDatafromBin->dstType = 1;  // INT4
    tilingDatafromBin->stepLoop = 16;
    tilingDatafromBin->numBlocks = 1;
    tilingDatafromBin->aicCoreNum = 1;
    tilingDatafromBin->aivCoreNum = 2;
    tilingDatafromBin->multiRowNumHeadCore = 1;
    tilingDatafromBin->headCoreNum = 0;
    tilingDatafromBin->rowPerHeadCore = 1;
    tilingDatafromBin->rowPerCubeheadCore = 1;
    tilingDatafromBin->rowPerCubeTailCore = 1;
    tilingDatafromBin->rowPerVectorTailCore = 1;
    tilingDatafromBin->rowPerVectorLastCore = 0;
    tilingDatafromBin->lastUbRows = 1;
    tilingDatafromBin->ubSize = 196608;

    ICPU_SET_TILING_KEY(1);  // FP16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        rotate_quant, blockDim, x_input, rot_input, y_output, scale_output, workSpace,
        (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x_input);
    AscendC::GmFree(rot_input);
    AscendC::GmFree(y_output);
    AscendC::GmFree(scale_output);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

// BF16 + INT8, larger shape K=256
TEST_F(rotate_quant_test, test_case_rotate_quant_bf16_int8_k256)
{
    uint32_t M = 4;
    uint32_t N = 256;
    uint32_t K = 256;
    size_t inputByteSize = M * N * sizeof(uint16_t);
    size_t rotByteSize = K * K * sizeof(uint16_t);
    size_t outputByteSize = M * N * sizeof(int8_t);
    size_t scaleByteSize = M * sizeof(float);
    size_t workspaceByteSize = M * N * sizeof(float);
    size_t tiling_data_size = sizeof(RotateQuantTilingData);
    uint32_t blockDim = 24;

    uint8_t* x_input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* rot_input = (uint8_t*)AscendC::GmAlloc(rotByteSize);
    uint8_t* y_output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* scale_output = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceByteSize + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    RotateQuantTilingData* tilingDatafromBin = reinterpret_cast<RotateQuantTilingData*>(tiling);
    memset(tilingDatafromBin, 0, tiling_data_size);

    tilingDatafromBin->M = M;
    tilingDatafromBin->N = N;
    tilingDatafromBin->K = K;
    tilingDatafromBin->loopM = 1;
    tilingDatafromBin->dstType = 0;  // INT8
    tilingDatafromBin->stepLoop = 16;
    tilingDatafromBin->numBlocks = 1;
    tilingDatafromBin->aicCoreNum = 1;
    tilingDatafromBin->aivCoreNum = 2;
    tilingDatafromBin->multiRowNumHeadCore = 4;
    tilingDatafromBin->headCoreNum = 0;
    tilingDatafromBin->rowPerHeadCore = 4;
    tilingDatafromBin->rowPerCubeheadCore = 4;
    tilingDatafromBin->rowPerCubeTailCore = 4;
    tilingDatafromBin->rowPerVectorTailCore = 2;
    tilingDatafromBin->rowPerVectorLastCore = 2;
    tilingDatafromBin->lastUbRows = 4;
    tilingDatafromBin->ubSize = 196608;

    ICPU_SET_TILING_KEY(0);  // BF16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        rotate_quant, blockDim, x_input, rot_input, y_output, scale_output, workSpace,
        (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x_input);
    AscendC::GmFree(rot_input);
    AscendC::GmFree(y_output);
    AscendC::GmFree(scale_output);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}
