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
#include <limits>
#include <float.h>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "max_pool_with_argmax_tiling_def.h"
#include "data_utils.h"

#include <cstdint>
using namespace std;


extern "C" __global__ __aicore__ void max_pool_with_argmax(GM_ADDR x, GM_ADDR y, GM_ADDR argmax,
                                                           GM_ADDR workspace, GM_ADDR tiling)

class max_pool_with_argmax_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "max_pool_with_argmax_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "max_pool_with_argmax_test TearDown\n" << endl;
    }
};

TEST_F(max_pool_with_argmax_test, test_case_nhwc_bigc_800001)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 17 * 14 * 8 * 1 * sizeof(bfloat16_t);
    size_t outputByteSize = 17 * 4 * 1 * 11 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 17 * 4 * 1 * 11 * sizeof(int32_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 11;
    tilingDatafromBin->hInput = 14;
    tilingDatafromBin->wInput = 8;
    tilingDatafromBin->hOutput = 4;
    tilingDatafromBin->wOutput = 1;
    tilingDatafromBin->hKernel = 5;
    tilingDatafromBin->wKernel = 6;
    tilingDatafromBin->hStride = 3;
    tilingDatafromBin->wStride = 6;
    tilingDatafromBin->padLeft = 9;
    tilingDatafromBin->padTop = 0;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 17;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 4;
    tilingDatafromBin->wOutputInner = 1;
    tilingDatafromBin->wOutputTail = 1;
    tilingDatafromBin->wOutputOuter = 1;
    tilingDatafromBin->cOutputInner = 11;
    tilingDatafromBin->cOutputTail = 11;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 2;
    tilingDatafromBin->tailCoreProcessNum = 2;
    tilingDatafromBin->usedCoreNum = 34;
    tilingDatafromBin->inputBufferSize = 960;
    tilingDatafromBin->maxValueBufferSize = 32;
    tilingDatafromBin->argmaxBufferSize = 128;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(800001UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_bigc_800011)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 344 * 2 * 2 * 2 * sizeof(bfloat16_t);
    size_t outputByteSize = 344 * 1 * 1 * 2 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 344 * 1 * 1 * 2 * sizeof(int32_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 2;
    tilingDatafromBin->hInput = 2;
    tilingDatafromBin->wInput = 2;
    tilingDatafromBin->hOutput = 1;
    tilingDatafromBin->wOutput = 1;
    tilingDatafromBin->hKernel = 2;
    tilingDatafromBin->wKernel = 2;
    tilingDatafromBin->hStride = 8303;
    tilingDatafromBin->wStride = 2;
    tilingDatafromBin->padLeft = 0;
    tilingDatafromBin->padTop = 0;
    tilingDatafromBin->nOutputInner = 5;
    tilingDatafromBin->nOutputTail = 4;
    tilingDatafromBin->nOutputOuter = 69;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 1;
    tilingDatafromBin->wOutputInner = 1;
    tilingDatafromBin->wOutputTail = 1;
    tilingDatafromBin->wOutputOuter = 1;
    tilingDatafromBin->cOutputInner = 2;
    tilingDatafromBin->cOutputTail = 2;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 2;
    tilingDatafromBin->tailCoreProcessNum = 1;
    tilingDatafromBin->usedCoreNum = 35;
    tilingDatafromBin->inputBufferSize = 640;
    tilingDatafromBin->maxValueBufferSize = 160;
    tilingDatafromBin->argmaxBufferSize = 320;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(800011UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_bigc_800002)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 17 * 14 * 8 * 11 * sizeof(bfloat16_t);
    size_t outputByteSize = 17 * 4 * 1 * 11 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 17 * 4 * 1 * 11 * sizeof(int64_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 19;
    tilingDatafromBin->hInput = 5;
    tilingDatafromBin->wInput = 7;
    tilingDatafromBin->hOutput = 2;
    tilingDatafromBin->wOutput = 7;
    tilingDatafromBin->hKernel = 4;
    tilingDatafromBin->wKernel = 2;
    tilingDatafromBin->hStride = 4;
    tilingDatafromBin->wStride = 1;
    tilingDatafromBin->padLeft = 0;
    tilingDatafromBin->padTop = 1;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 17;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 2;
    tilingDatafromBin->wOutputInner = 6;
    tilingDatafromBin->wOutputTail = 1;
    tilingDatafromBin->wOutputOuter = 2;
    tilingDatafromBin->cOutputInner = 19;
    tilingDatafromBin->cOutputTail = 19;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 2;
    tilingDatafromBin->tailCoreProcessNum = 2;
    tilingDatafromBin->usedCoreNum = 34;
    tilingDatafromBin->inputBufferSize = 1792;
    tilingDatafromBin->maxValueBufferSize = 384;
    tilingDatafromBin->argmaxBufferSize = 1536;
    tilingDatafromBin->isPad = 1;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(800002UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_bigc_800012)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 2 * 2 * 1 * 79828 * sizeof(bfloat16_t);
    size_t outputByteSize = 2 * 1 * 1 * 79828 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 2 * 1 * 1 * 79828 * sizeof(int64_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 79828;
    tilingDatafromBin->hInput = 2;
    tilingDatafromBin->wInput = 1;
    tilingDatafromBin->hOutput = 1;
    tilingDatafromBin->wOutput = 1;
    tilingDatafromBin->hKernel = 2;
    tilingDatafromBin->wKernel = 2;
    tilingDatafromBin->hStride = 2;
    tilingDatafromBin->wStride = 2;
    tilingDatafromBin->padLeft = 0;
    tilingDatafromBin->padTop = 0;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 2;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 1;
    tilingDatafromBin->wOutputInner = 1;
    tilingDatafromBin->wOutputTail = 1;
    tilingDatafromBin->wOutputOuter = 1;
    tilingDatafromBin->cOutputInner = 2560;
    tilingDatafromBin->cOutputTail = 468;
    tilingDatafromBin->cOutputOuter = 32;
    tilingDatafromBin->normalCoreProcessNum = 1;
    tilingDatafromBin->tailCoreProcessNum = 1;
    tilingDatafromBin->usedCoreNum = 64;
    tilingDatafromBin->inputBufferSize = 20480;
    tilingDatafromBin->maxValueBufferSize = 5120;
    tilingDatafromBin->argmaxBufferSize = 20480;
    tilingDatafromBin->isPad = 1;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(800012UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_smallc_700001)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 3 * 7 * 5871 * 3 * sizeof(bfloat16_t);
    size_t outputByteSize = 3 * 3 * 587 * 3 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 3 * 3 * 587 * 3 * sizeof(int64_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 3;
    tilingDatafromBin->hInput = 7;
    tilingDatafromBin->wInput = 5871;
    tilingDatafromBin->hOutput = 3;
    tilingDatafromBin->wOutput = 587;
    tilingDatafromBin->hKernel = 2;
    tilingDatafromBin->wKernel = 2;
    tilingDatafromBin->hStride = 2;
    tilingDatafromBin->wStride = 10;
    tilingDatafromBin->padLeft = 0;
    tilingDatafromBin->padTop = 0;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 3;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 3;
    tilingDatafromBin->wOutputInner = 83;
    tilingDatafromBin->wOutputTail = 6;
    tilingDatafromBin->wOutputOuter = 8;
    tilingDatafromBin->cOutputInner = 3;
    tilingDatafromBin->cOutputTail = 3;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 2;
    tilingDatafromBin->tailCoreProcessNum = 2;
    tilingDatafromBin->usedCoreNum = 36;
    tilingDatafromBin->inputBufferSize = 52608;
    tilingDatafromBin->maxValueBufferSize = 2656;
    tilingDatafromBin->argmaxBufferSize = 10624;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(700001UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_smallc_700011)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 4 * 2218 * 4 * 15 * sizeof(bfloat16_t);
    size_t outputByteSize = 4 * 1109 * 1 * 15 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 4 * 1109 * 1 * 15 * sizeof(int32_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 15;
    tilingDatafromBin->hInput = 2218;
    tilingDatafromBin->wInput = 4;
    tilingDatafromBin->hOutput = 1109;
    tilingDatafromBin->wOutput = 1;
    tilingDatafromBin->hKernel = 2;
    tilingDatafromBin->wKernel = 2;
    tilingDatafromBin->hStride = 2;
    tilingDatafromBin->wStride = 1068;
    tilingDatafromBin->padLeft = 0;
    tilingDatafromBin->padTop = 0;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 4;
    tilingDatafromBin->hOutputInner = 73;
    tilingDatafromBin->hOutputTail = 14;
    tilingDatafromBin->hOutputOuter = 16;
    tilingDatafromBin->wOutputInner = 1;
    tilingDatafromBin->wOutputTail = 1;
    tilingDatafromBin->wOutputOuter = 1;
    tilingDatafromBin->cOutputInner = 15;
    tilingDatafromBin->cOutputTail = 15;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 1;
    tilingDatafromBin->tailCoreProcessNum = 1;
    tilingDatafromBin->usedCoreNum = 64;
    tilingDatafromBin->inputBufferSize = 9344;
    tilingDatafromBin->maxValueBufferSize = 2336;
    tilingDatafromBin->argmaxBufferSize = 4672;
    tilingDatafromBin->isPad = 0;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(700011UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nhwc_smallc_700002)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    size_t inputByteSize = 25 * 19 * 20 * 24 * sizeof(bfloat16_t);
    size_t outputByteSize = 25 * 3 * 4 * 24 * sizeof(bfloat16_t);
    size_t argmaxByteSize = 25 * 3 * 4 * 24 * sizeof(int32_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxNHWCTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxNHWCTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxNHWCTilingCommonData*>(tiling);
    tilingDatafromBin->cInput = 24;
    tilingDatafromBin->hInput = 19;
    tilingDatafromBin->wInput = 20;
    tilingDatafromBin->hOutput = 3;
    tilingDatafromBin->wOutput = 4;
    tilingDatafromBin->hKernel = 8;
    tilingDatafromBin->wKernel = 8;
    tilingDatafromBin->hStride = 7;
    tilingDatafromBin->wStride = 6;
    tilingDatafromBin->padLeft = 3;
    tilingDatafromBin->padTop = 1;
    tilingDatafromBin->nOutputInner = 1;
    tilingDatafromBin->nOutputTail = 1;
    tilingDatafromBin->nOutputOuter = 25;
    tilingDatafromBin->hOutputInner = 1;
    tilingDatafromBin->hOutputTail = 1;
    tilingDatafromBin->hOutputOuter = 3;
    tilingDatafromBin->wOutputInner = 4;
    tilingDatafromBin->wOutputTail = 4;
    tilingDatafromBin->wOutputOuter = 1;
    tilingDatafromBin->cOutputInner = 24;
    tilingDatafromBin->cOutputTail = 24;
    tilingDatafromBin->cOutputOuter = 1;
    tilingDatafromBin->normalCoreProcessNum = 2;
    tilingDatafromBin->tailCoreProcessNum = 1;
    tilingDatafromBin->usedCoreNum = 38;
    tilingDatafromBin->inputBufferSize = 13312;
    tilingDatafromBin->maxValueBufferSize = 256;
    tilingDatafromBin->argmaxBufferSize = 512;
    tilingDatafromBin->isPad = 1;
    tilingDatafromBin->hKernelInner = 0;
    tilingDatafromBin->hKernelTail = 0;
    tilingDatafromBin->hKernelOuter = 0;
    tilingDatafromBin->wKernelInner = 0;
    tilingDatafromBin->wKernelTail = 0;
    tilingDatafromBin->wKernelOuter = 0;

    ICPU_SET_TILING_KEY(700002UL);

    ICPU_RUN_KF(max_pool_with_argmax, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nchw_simt_500001)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 256;
    size_t inputByteSize = 20 * 5 * 4 * 12 * sizeof(half);
    size_t outputByteSize = 20 * 5 * 1 * 2 * sizeof(half);
    size_t argmaxByteSize = 20 * 5 * 1 * 2  * sizeof(int32_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxSimtTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxSimtTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxSimtTilingCommonData*>(tiling);
    tilingDatafromBin->threadNums = 200;
    tilingDatafromBin->blockNums = 1;
    tilingDatafromBin->nDim = 20;
    tilingDatafromBin->cDim = 5;
    tilingDatafromBin->hInDim = 4;
    tilingDatafromBin->wInDim = 12;
    tilingDatafromBin->hOutDim = 1;
    tilingDatafromBin->wOutDim = 2;
    tilingDatafromBin->kSizeH = 3;
    tilingDatafromBin->kSizeW = 6;
    tilingDatafromBin->stridesH = 3;
    tilingDatafromBin->stridesW = 5;
    tilingDatafromBin->padH = 0;
    tilingDatafromBin->padW = 0;
    tilingDatafromBin->includeBatchInIndex = 0;

    ICPU_SET_TILING_KEY(500001UL);

    ICPU_RUN_KF(max_pool_with_argmax, blockDim, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(max_pool_with_argmax_test, test_case_nchw_simt_500101)
{
    AscendC:: SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 256;
    size_t inputByteSize = 3 * 12 * 3 * 3311 * sizeof(float);
    size_t outputByteSize = 3 * 12 * 2 * 828 * sizeof(float);
    size_t argmaxByteSize = 3 * 12 * 2 * 828 * sizeof(int64_t);
    size_t tilingDataSize = sizeof(MaxPoolWithArgmaxSimtTilingCommonData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(argmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    char* path_ = get_current_dir_name();
    string path(path_);

    MaxPoolWithArgmaxSimtTilingCommonData* tilingDatafromBin =
        reinterpret_cast<MaxPoolWithArgmaxSimtTilingCommonData*>(tiling);
    tilingDatafromBin->threadNums = 256;
    tilingDatafromBin->blockNums = 64;
    tilingDatafromBin->nDim = 3;
    tilingDatafromBin->cDim = 12;
    tilingDatafromBin->hInDim = 3;
    tilingDatafromBin->wInDim = 3311;
    tilingDatafromBin->hOutDim = 2;
    tilingDatafromBin->wOutDim = 828;
    tilingDatafromBin->kSizeH = 2;
    tilingDatafromBin->kSizeW = 2;
    tilingDatafromBin->stridesH = 2;
    tilingDatafromBin->stridesW = 4;
    tilingDatafromBin->padH = 0;
    tilingDatafromBin->padW = 0;
    tilingDatafromBin->includeBatchInIndex = 0;

    ICPU_SET_TILING_KEY(500101UL);

    ICPU_RUN_KF(max_pool_with_argmax, blockDim, input, out, argmax, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}