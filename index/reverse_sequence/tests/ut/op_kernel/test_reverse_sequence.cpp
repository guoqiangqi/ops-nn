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
 * \file test_reverse_sequence.cpp
 * \brief kernel UT for reverse_sequence
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "../../../op_kernel/arch35/reverse_sequence_struct.h"

using namespace std;
using namespace ReverseSequence;

extern "C" __global__ __aicore__ void reverse_sequence(
    GM_ADDR x, GM_ADDR seq_lengths, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class reverse_sequence_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "reverse_sequence_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "reverse_sequence_test TearDown\n" << endl; }
};

// SIMT mode: x shape [2, 3, 4] INT8, seq_lengths [2] INT32, tiling key 0
TEST_F(reverse_sequence_test, test_simt_int8_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t seqEleNums = 2; // batch_dim=0

    size_t xByteSize = xEleNums * sizeof(int8_t);
    size_t seqByteSize = seqEleNums * sizeof(int32_t);
    size_t yByteSize = xEleNums * sizeof(int8_t);
    size_t tilingSize = sizeof(ReverseSequenceSimtTilingData4RegBase);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceSimtTilingData4RegBase tilingData = {};
    tilingData.batchDim = 2;
    tilingData.seqDim = 3;
    tilingData.reverseSize = 4;
    tilingData.batchSize = 1;
    tilingData.perCoreHandleNums = 24;
    tilingData.xUbFactor = 28608;
    tilingData.usedCoreNums = 1;
    tilingData.xUbLoop = 1;
    tilingData.xTailUbLoopSize = 24;
    tilingData.xTailCoreLoop = 1;
    tilingData.xTailCoreTailLoopSize = 24;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// SIMT mode: x shape [2, 3, 4] FP16, seq_lengths [2] INT32, tiling key 16
TEST_F(reverse_sequence_test, test_simt_fp16_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t seqEleNums = 2;

    size_t xByteSize = xEleNums * sizeof(uint16_t); // FP16
    size_t seqByteSize = seqEleNums * sizeof(int32_t);
    size_t yByteSize = xEleNums * sizeof(uint16_t);
    size_t tilingSize = sizeof(ReverseSequenceSimtTilingData4RegBase);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceSimtTilingData4RegBase tilingData = {};
    tilingData.batchDim = 2;
    tilingData.seqDim = 3;
    tilingData.reverseSize = 4;
    tilingData.batchSize = 1;
    tilingData.perCoreHandleNums = 24;
    tilingData.xUbFactor = 28608;
    tilingData.usedCoreNums = 1;
    tilingData.xUbLoop = 1;
    tilingData.xTailUbLoopSize = 24;
    tilingData.xTailCoreLoop = 1;
    tilingData.xTailCoreTailLoopSize = 24;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(16);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// SIMT mode: x shape [2, 3, 4] FP32, seq_lengths [2] INT64, tiling key 32
TEST_F(reverse_sequence_test, test_simt_fp32_int64)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t seqEleNums = 2;

    size_t xByteSize = xEleNums * sizeof(float);
    size_t seqByteSize = seqEleNums * sizeof(int64_t);
    size_t yByteSize = xEleNums * sizeof(float);
    size_t tilingSize = sizeof(ReverseSequenceSimtTilingData4RegBase);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceSimtTilingData4RegBase tilingData = {};
    tilingData.batchDim = 2;
    tilingData.seqDim = 3;
    tilingData.reverseSize = 4;
    tilingData.batchSize = 1;
    tilingData.perCoreHandleNums = 24;
    tilingData.xUbFactor = 14304;
    tilingData.usedCoreNums = 1;
    tilingData.xUbLoop = 1;
    tilingData.xTailUbLoopSize = 24;
    tilingData.xTailCoreLoop = 1;
    tilingData.xTailCoreTailLoopSize = 24;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// SIMT mode: x shape [2, 3, 4] INT64, seq_lengths [2] INT32, tiling key 48
TEST_F(reverse_sequence_test, test_simt_int64_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t seqEleNums = 2;

    size_t xByteSize = xEleNums * sizeof(int64_t);
    size_t seqByteSize = seqEleNums * sizeof(int32_t);
    size_t yByteSize = xEleNums * sizeof(int64_t);
    size_t tilingSize = sizeof(ReverseSequenceSimtTilingData4RegBase);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceSimtTilingData4RegBase tilingData = {};
    tilingData.batchDim = 2;
    tilingData.seqDim = 3;
    tilingData.reverseSize = 4;
    tilingData.batchSize = 1;
    tilingData.perCoreHandleNums = 24;
    tilingData.xUbFactor = 7152;
    tilingData.usedCoreNums = 1;
    tilingData.xUbLoop = 1;
    tilingData.xTailUbLoopSize = 24;
    tilingData.xTailCoreLoop = 1;
    tilingData.xTailCoreTailLoopSize = 24;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(48);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// BAS mode: x shape [2, 3, 2, 2] UINT8, seq_lengths [2] INT64, tiling key 66
TEST_F(reverse_sequence_test, test_bas_uint8_int64)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 2;
    int64_t xDim3 = 2;
    int64_t xEleNums = xDim0 * xDim1 * xDim2 * xDim3; // 24
    int64_t seqEleNums = 2;

    size_t xByteSize = xEleNums * sizeof(uint8_t);
    size_t seqByteSize = seqEleNums * sizeof(int64_t);
    size_t yByteSize = xEleNums * sizeof(uint8_t);
    size_t tilingSize = sizeof(ReverseSequenceBASTilingData);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceBASTilingData tilingData = {};
    tilingData.bDim = 2;
    tilingData.aDim = 6;
    tilingData.sDim = 2;
    tilingData.blockFactor = 0;
    tilingData.blockTail = 1;
    tilingData.ubFactorB = 2;
    tilingData.ubFactorA = 6;
    tilingData.ubFactorS = 2;
    tilingData.bLoop = 1;
    tilingData.aLoop = 1;
    tilingData.sLoop = 1;
    tilingData.inUbSize = 32;
    tilingData.seqUbByte = 32;
    tilingData.threadNumX = 12;
    tilingData.usedCoreNum = 1;
    tilingData.splitMode = 3;
    tilingData.dtypeSize = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(66);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// BSA mode: x shape [2, 3, 2, 2] INT64, seq_lengths [3] INT64, tiling key using BSA mode
TEST_F(reverse_sequence_test, test_bsa_int64_int64)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 2;
    int64_t xDim3 = 2;
    int64_t xEleNums = xDim0 * xDim1 * xDim2 * xDim3; // 24
    int64_t seqEleNums = 3;

    size_t xByteSize = xEleNums * sizeof(int64_t);
    size_t seqByteSize = seqEleNums * sizeof(int64_t);
    size_t yByteSize = xEleNums * sizeof(int64_t);
    size_t tilingSize = sizeof(ReverseSequenceBSATilingData);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceBSATilingData tilingData = {};
    tilingData.bDim = 2;
    tilingData.sDim = 3;
    tilingData.aDim = 4;
    tilingData.blockFactor = 1;
    tilingData.blockTail = 0;
    tilingData.ubFactorB = 1;
    tilingData.ubFactorS = 1;
    tilingData.ubFactorA = 1;
    tilingData.bLoop = 2;
    tilingData.sLoop = 3;
    tilingData.aLoop = 4;
    tilingData.inUbSize = 24;
    tilingData.usedCoreNum = 1;
    tilingData.gatherMode = 0;
    tilingData.copyMode = 0;
    tilingData.splitMode = 0;
    tilingData.gatherUbSize = 0;
    tilingData.dtypeSize = 8;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(82);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// BS mode: x shape [3, 5] INT16, seq_lengths [3] INT64, tiling key using BS mode
TEST_F(reverse_sequence_test, test_bs_int16_int64)
{
    int64_t xDim0 = 3;
    int64_t xDim1 = 5;
    int64_t xEleNums = xDim0 * xDim1; // 15
    int64_t seqEleNums = 3;

    size_t xByteSize = xEleNums * sizeof(int16_t);
    size_t seqByteSize = seqEleNums * sizeof(int64_t);
    size_t yByteSize = xEleNums * sizeof(int16_t);
    size_t tilingSize = sizeof(ReverseSequenceBSTilingData);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceBSTilingData tilingData = {};
    tilingData.bDim = 3;
    tilingData.sDim = 5;
    tilingData.aDim = 1;
    tilingData.blockFactor = 1;
    tilingData.blockTail = 0;
    tilingData.ubFactorA = 1;
    tilingData.ubFactorB = 1;
    tilingData.ubFactorS = 1;
    tilingData.aLoop = 1;
    tilingData.bLoop = 3;
    tilingData.sLoop = 5;
    tilingData.inUbSize = 15;
    tilingData.usedCoreNum = 1;
    tilingData.splitMode = 0;
    tilingData.dtypeSize = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(114);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// SBA mode: x shape [2, 3, 2, 2] INT16, seq_lengths [3] INT64, tiling key using SBA mode
TEST_F(reverse_sequence_test, test_sba_int16_int64)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 2;
    int64_t xDim3 = 2;
    int64_t xEleNums = xDim0 * xDim1 * xDim2 * xDim3; // 24
    int64_t seqEleNums = 3;

    size_t xByteSize = xEleNums * sizeof(int16_t);
    size_t seqByteSize = seqEleNums * sizeof(int64_t);
    size_t yByteSize = xEleNums * sizeof(int16_t);
    size_t tilingSize = sizeof(ReverseSequenceA1SBATilingData);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* seq_lengths = (uint8_t*)AscendC::GmAlloc(seqByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    ReverseSequenceA1SBATilingData tilingData = {};
    tilingData.a1Dim = 1;
    tilingData.sDim = 3;
    tilingData.bDim = 2;
    tilingData.aDim = 4;
    tilingData.blockFactor = 1;
    tilingData.blockTail = 0;
    tilingData.ubFactorA1 = 1;
    tilingData.ubFactorS = 1;
    tilingData.ubFactorB = 1;
    tilingData.ubFactorA = 1;
    tilingData.a1Loop = 1;
    tilingData.bLoop = 2;
    tilingData.sLoop = 3;
    tilingData.aLoop = 4;
    tilingData.inUbSize = 24;
    tilingData.usedCoreNum = 1;
    tilingData.splitMode = 0;
    tilingData.dtypeSize = 2;
    tilingData.batchSize = 1;
    tilingData.reverseSize = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(146);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(reverse_sequence, numBlocks, x, seq_lengths, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(seq_lengths);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}