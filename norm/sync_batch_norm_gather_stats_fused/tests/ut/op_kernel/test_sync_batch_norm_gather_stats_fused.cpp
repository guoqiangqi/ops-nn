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
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningMean, GM_ADDR runningVar, GM_ADDR meanAllOut,
    GM_ADDR invstdAllOut, GM_ADDR runningMeanOut, GM_ADDR runningVarOut, GM_ADDR workspace, GM_ADDR tiling);

class sync_batch_norm_gather_stats_fused_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sync_batch_norm_gather_stats_fused_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sync_batch_norm_gather_stats_fused_test TearDown" << endl;
    }
};

TEST_F(sync_batch_norm_gather_stats_fused_test, sync_batch_norm_gather_stats_fused_case_01)
{
    size_t N = 256;
    size_t C = 1;
    
    size_t meanByteSize = N * C * sizeof(float);
    size_t invstdByteSize = N * C * sizeof(float);
    size_t countsByteSize = N * sizeof(float);
    size_t runningMeanByteSize = C * sizeof(float);
    size_t runningVarByteSize = C * sizeof(float);
    size_t meanAllByteSize = C * sizeof(float);
    size_t invstdAllByteSize = C * sizeof(float);
    size_t runningMeanOutByteSize = C * sizeof(float);
    size_t runningVarOutByteSize = C * sizeof(float);
    size_t tiling_data_size = sizeof(SyncBatchNormGatherStatsFusedTilingDataCommon);

    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invstd = (uint8_t*)AscendC::GmAlloc(invstdByteSize);
    uint8_t* counts = (uint8_t*)AscendC::GmAlloc(countsByteSize);
    uint8_t* runningVar = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);
    uint8_t* runningMean = (uint8_t*)AscendC::GmAlloc(runningVarByteSize);

    uint8_t* meanAll = (uint8_t*)AscendC::GmAlloc(meanAllByteSize);
    uint8_t* invstdAll = (uint8_t*)AscendC::GmAlloc(invstdAllByteSize);
    uint8_t* runningVarOut = (uint8_t*)AscendC::GmAlloc(runningVarOutByteSize);
    uint8_t* runningMeanOut = (uint8_t*)AscendC::GmAlloc(runningMeanOutByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(56 * 4 + 16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon*>(tiling);

    tilingDatafromBin->nLength = N;
    tilingDatafromBin->cLength = C;
    
    int64_t blockFormer = 7;
    int64_t blockNum = 37;
    int64_t blockTail = 4;
    tilingDatafromBin->blockNum = blockNum;
    tilingDatafromBin->blockFormer = blockFormer;
    tilingDatafromBin->blockTail = blockTail;
    
    int64_t cAlignV = 8;
    int64_t cAlignM = 8;
    tilingDatafromBin->cAlignV = cAlignV;
    tilingDatafromBin->cAlignM = cAlignM;
    tilingDatafromBin->cBufferByteSize = cAlignM * 4;
    int64_t ubFormer = 7;
    int64_t ubLoopOfFormerBlock = 1;
    int64_t ubLoopOfTailBlock = 1;
    int64_t ubTailOfFormerBlock = 7;
    int64_t ubTailOfTailBlock = 4;
    tilingDatafromBin->ubFormer = ubFormer;
    tilingDatafromBin->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tilingDatafromBin->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tilingDatafromBin->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tilingDatafromBin->ubTailOfTailBlock = ubTailOfTailBlock;
    
    tilingDatafromBin->wholeBufferByteSize = ubFormer * cAlignM * 4;
    tilingDatafromBin->nBufferByteSize = ((ubFormer * 4 + 31) / 32) * 32;
    tilingDatafromBin->nBrcbBufferByteSize = ((ubFormer + 7) / 8) * 8 * 32;
    tilingDatafromBin->wholeBufferElemNums = ubFormer * cAlignM;
    
    tilingDatafromBin->momentum = 0.1f;
    tilingDatafromBin->eps = 1e-5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint32_t blockDim = tilingDatafromBin->blockNum;

    ICPU_SET_TILING_KEY(301);
    ICPU_RUN_KF(
        sync_batch_norm_gather_stats_fused, blockDim, mean, invstd, counts, runningMean, runningVar,
        meanAll, invstdAll, runningMeanOut, runningVarOut, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(mean);
    AscendC::GmFree(invstd);
    AscendC::GmFree(counts);
    AscendC::GmFree(runningVar);
    AscendC::GmFree(runningMean);
    AscendC::GmFree(meanAll);
    AscendC::GmFree(invstdAll);
    AscendC::GmFree(runningMeanOut);
    AscendC::GmFree(runningVarOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}