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
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "data_utils.h"
#include "sync_batch_norm_gather_stats_fused_tiling_def.h"
#include "tikicpulib.h"

using namespace std;

extern "C" __global__ __aicore__ void sync_batch_norm_gather_stats_fused(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar, GM_ADDR countsSum,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut, GM_ADDR workspace, GM_ADDR tiling);

class sync_batch_norm_gather_stats_fused_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sync_batch_norm_gather_stats_fused_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sync_batch_norm_gather_stats_fused_test TearDown\n" << endl;
    }
};

TEST_F(sync_batch_norm_gather_stats_fused_test, test_case_101_fp32_common)
{
    size_t N = 4;
    size_t C = 256;
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t countsSumByteSize = N * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataCommon);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* countsSum = (uint8_t*)AscendC::GmAlloc(countsSumByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataCommon* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataCommon*>(tiling);

    tilingDatafromBin->nLength = 4;
    tilingDatafromBin->cLength = 256;
    tilingDatafromBin->blockNum = 43;
    tilingDatafromBin->blockFormer = 6;
    tilingDatafromBin->blockTail = 4;
    tilingDatafromBin->ubFormer = 256;
    tilingDatafromBin->ubLoop = 1;
    tilingDatafromBin->ubTail = 256;
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(101);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningVar, countsSum,
        meanAll, invstdAll, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(countsSum);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(sync_batch_norm_gather_stats_fused_test, test_case_102_fp16_common)
{
    size_t N = 4;
    size_t C = 256;
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t countsSumByteSize = N * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataCommon);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* countsSum = (uint8_t*)AscendC::GmAlloc(countsSumByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataCommon* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataCommon*>(tiling);

    tilingDatafromBin->nLength = 4;
    tilingDatafromBin->cLength = 256;
    tilingDatafromBin->blockNum = 48;
    tilingDatafromBin->blockFormer = 6;
    tilingDatafromBin->blockTail = 4;
    tilingDatafromBin->ubFormer = 256;
    tilingDatafromBin->ubLoop = 1;
    tilingDatafromBin->ubTail = 256;
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(102);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningVar, countsSum,
        meanAll, invstdAll, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(countsSum);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(sync_batch_norm_gather_stats_fused_test, test_case_201_fp32_workspace)
{
    size_t N = 4;
    size_t C = 512;
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t countsSumByteSize = N * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataWorkspace);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* countsSum = (uint8_t*)AscendC::GmAlloc(countsSumByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataWorkspace* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataWorkspace*>(tiling);

    tilingDatafromBin->nLength = 4;
    tilingDatafromBin->cLength = 512;
    tilingDatafromBin->blockNum = 48;
    tilingDatafromBin->blockFormer = 11;
    tilingDatafromBin->blockTail = 8;
    tilingDatafromBin->ubFormerOfFormer = 256;
    tilingDatafromBin->ubTailOfFormer = 256;
    tilingDatafromBin->ubLoopOfFormer = 1;
    tilingDatafromBin->ubFormerOfTail = 256;
    tilingDatafromBin->ubTailOfTail = 256;
    tilingDatafromBin->ubLoopOfTail = 1;
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(201);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningVar, countsSum,
        meanAll, invstdAll, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(countsSum);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(sync_batch_norm_gather_stats_fused_test, test_case_301_fp32_first_axis_common)
{
    size_t N = 256;
    size_t C = 4;
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t countsSumByteSize = N * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* countsSum = (uint8_t*)AscendC::GmAlloc(countsSumByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc((48 + 2) * 16 * 4 + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon*>(tiling);

    tilingDatafromBin->nLength = 256;
    tilingDatafromBin->cLength = 4;
    tilingDatafromBin->cAlignV = 8;
    tilingDatafromBin->cAlignM = 8;
    tilingDatafromBin->blockNum = 43;
    tilingDatafromBin->blockFormer = 6;
    tilingDatafromBin->blockTail = 2;
    tilingDatafromBin->ubFormer = 256;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = 256;
    tilingDatafromBin->ubTailOfTailBlock = 256;
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(301);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningVar, countsSum,
        meanAll, invstdAll, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(countsSum);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(sync_batch_norm_gather_stats_fused_test, test_case_401_fp32_first_axis_workspace)
{
    size_t N = 512;
    size_t C = 8;
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t countsSumByteSize = N * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataFirstAxisWorkspace);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* countsSum = (uint8_t*)AscendC::GmAlloc(countsSumByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc((48 + 2) * 16 * 4 + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataFirstAxisWorkspace* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataFirstAxisWorkspace*>(tiling);

    tilingDatafromBin->nLength = 512;
    tilingDatafromBin->cLength = 8;
    tilingDatafromBin->cAlignV = 16;
    tilingDatafromBin->blockNum = 47;
    tilingDatafromBin->blockFormer = 11;
    tilingDatafromBin->blockTail = 6;
    tilingDatafromBin->ubFormer = 512;
    tilingDatafromBin->ubTail = 512;
    tilingDatafromBin->ubLoop = 1;
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(401);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningVar, countsSum,
        meanAll, invstdAll, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(countsSum);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}