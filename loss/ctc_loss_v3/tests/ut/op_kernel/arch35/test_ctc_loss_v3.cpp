/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file test_ctc_loss_v3.cpp
 * \brief CTCLossV3 arch35 kernel UT.
 */

#include <array>
#include <cstring>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "ctc_loss_v3_arch35_tiling_def.h"
#include "arch35/ctc_loss_v3.cpp"

#ifndef DTYPE_TARGET_LENGTHS
#define DTYPE_TARGET_LENGTHS DTYPE_TARGETS
#endif

using namespace std;

class CTCLossV3Arch35Kernel : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "CTCLossV3Arch35Kernel SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "CTCLossV3Arch35Kernel TearDown\n" << endl; }
};

template <typename T>
void TestCTCLossV3Kernel(vector<uint64_t>& logProbsShape, vector<uint64_t>& targetsShape,
                         vector<uint64_t>& inputLengthsShape, vector<uint64_t>& targetLengthsShape,
                         vector<uint64_t>& lossShape, vector<uint64_t>& logAlphaShape, uint64_t workspaceSize,
                         uint64_t blockDim, uint64_t tilingKey)
{
    uint64_t N = logProbsShape[1];
    uint64_t Time = logProbsShape[0];
    uint64_t C = logProbsShape[2];
    uint64_t maxTargetLength = targetLengthsShape[0];
    uint64_t laInputStride = 2 * maxTargetLength + 1;
    uint64_t simtBlockDimX = ((laInputStride + 31) / 32) * 32;
    uint64_t laBatchStride = Time * laInputStride;
    uint64_t targetsDimLength = targetsShape[1];

    size_t logProbsByteSize = N * Time * C * sizeof(T);
    size_t targetsByteSize = N * targetsDimLength * sizeof(int64_t);
    size_t inputLengthsByteSize = N * sizeof(int64_t);
    size_t targetLengthsByteSize = N * sizeof(int64_t);
    size_t lossByteSize = N * sizeof(T);
    size_t logAlphaByteSize = N * laBatchStride * sizeof(T);
    size_t tilingDataSize = sizeof(CTCLossV3TilingData4AscendC);

    uint8_t* log_probs = (uint8_t*)AscendC::GmAlloc(logProbsByteSize);
    uint8_t* targets = (uint8_t*)AscendC::GmAlloc(targetsByteSize);
    uint8_t* input_lengths = (uint8_t*)AscendC::GmAlloc(inputLengthsByteSize);
    uint8_t* target_lengths = (uint8_t*)AscendC::GmAlloc(targetLengthsByteSize);
    int64_t two = 2;
    for (size_t i = 0; i < targetLengthsByteSize; i += sizeof(int64_t)) {
        std::memcpy(target_lengths + i, &two, sizeof(int64_t));
    }
    for (size_t i = 0; i < inputLengthsByteSize; i += sizeof(int64_t)) {
        std::memcpy(input_lengths + i, &two, sizeof(int64_t));
    }
    for (size_t i = 0; i < targetsByteSize; i += sizeof(int64_t)) {
        std::memcpy(targets + i, &two, sizeof(int64_t));
    }
    float logProbValue = -1.0f;
    for (size_t i = 0; i < logProbsByteSize; i += sizeof(float)) {
        std::memcpy(log_probs + i, &logProbValue, sizeof(float));
    }
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossByteSize);
    uint8_t* log_alpha = (uint8_t*)AscendC::GmAlloc(logAlphaByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    CTCLossV3TilingData4AscendC* tilingDatafromBin = reinterpret_cast<CTCLossV3TilingData4AscendC*>(tiling);
    tilingDatafromBin->maxInputLength = Time;
    tilingDatafromBin->maxTargetLength = maxTargetLength;
    tilingDatafromBin->lpInputStride = N * C;
    tilingDatafromBin->lpBatchStride = C;
    tilingDatafromBin->lpCharStride = 1;
    tilingDatafromBin->laBatchStride = laBatchStride;
    tilingDatafromBin->laInputStride = laInputStride;
    tilingDatafromBin->laTargetStride = 1;
    tilingDatafromBin->tgTargetStride = 1;
    tilingDatafromBin->batchSize = N;
    tilingDatafromBin->blank = 0;
    tilingDatafromBin->zeroInfinity = 0;
    tilingDatafromBin->blockDimX = simtBlockDimX;
    tilingDatafromBin->blockDimY = 1;
    tilingDatafromBin->targetsDim = 2;
    tilingDatafromBin->tgBatchStride = targetsDimLength;
    tilingDatafromBin->workspaceSize = workspaceSize;
    tilingDatafromBin->gridY = 1;
    tilingDatafromBin->usedCoreNum = blockDim;

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF((ctc_loss_v3<CTC_LOSS_V3_TPL_KEY_TRUE, CTC_LOSS_V3_TPL_KEY_TRUE>), blockDim, log_probs, targets,
                input_lengths, target_lengths, loss, log_alpha, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(log_probs);
    AscendC::GmFree(targets);
    AscendC::GmFree(input_lengths);
    AscendC::GmFree(target_lengths);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_alpha);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(CTCLossV3Arch35Kernel, ctc_loss_v3_case_float_0)
{
    vector<uint64_t> logProbsShape = {32, 1, 1024};
    vector<uint64_t> targetsShape = {1, 32};
    vector<uint64_t> inputLengthsShape = {1};
    vector<uint64_t> targetLengthsShape = {2};
    vector<uint64_t> lossShape = {1};
    vector<uint64_t> logAlphaShape = {1, 32, 65};
    uint64_t workspaceSize = (65 + 32) * 4 * 4 * 1;
    uint64_t blockDim = 1;
    uint64_t tilingKey = 0;
    TestCTCLossV3Kernel<float>(logProbsShape, targetsShape, inputLengthsShape, targetLengthsShape, lossShape,
                               logAlphaShape, workspaceSize, blockDim, tilingKey);
}

TEST_F(CTCLossV3Arch35Kernel, ctc_loss_v3_case_float_large_symbleSet_0)
{
    vector<uint64_t> logProbsShape = {32, 1, 25240};
    vector<uint64_t> targetsShape = {1, 32};
    vector<uint64_t> inputLengthsShape = {1};
    vector<uint64_t> targetLengthsShape = {2};
    vector<uint64_t> lossShape = {1};
    vector<uint64_t> logAlphaShape = {1, 32, 65};
    uint64_t workspaceSize = (65 + 32) * 4 * 4 * 1;
    uint64_t blockDim = 1;
    uint64_t tilingKey = 0;
    TestCTCLossV3Kernel<float>(logProbsShape, targetsShape, inputLengthsShape, targetLengthsShape, lossShape,
                               logAlphaShape, workspaceSize, blockDim, tilingKey);
}
