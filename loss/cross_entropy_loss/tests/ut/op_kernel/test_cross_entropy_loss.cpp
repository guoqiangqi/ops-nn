/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_cross_entropy_loss.cpp
 * \brief
 */

#include <algorithm>
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "cross_entropy_loss_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void cross_entropy_loss(GM_ADDR input, GM_ADDR target, GM_ADDR weight, GM_ADDR loss,
                                                         GM_ADDR log_prob, GM_ADDR zloss, GM_ADDR lse_for_zloss,
                                                         GM_ADDR workspace, GM_ADDR tiling);

class cross_entropy_loss_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "cross_entropy_loss_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "cross_entropy_loss_test TearDown\n" << std::endl; }
};

TEST_F(cross_entropy_loss_test, test_case_bf16_mean)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'bf16' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(half);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(half);
    size_t lossOutSize = 1 * 1 * sizeof(half);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 16384;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 28800;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 0;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);
    ReadFile("./cross_entropy_loss_data/weight.bin", weightSize, weight, weightSize);

    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持_f用l_zss占位

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_mean)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'fp32' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(float);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(float);
    size_t lossOutSize = 1 * 1 * sizeof(float);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 32;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 4224 + 32;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 0;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);
    ReadFile("./cross_entropy_loss_data/weight.bin", weightSize, weight, weightSize);

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp16_mean)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'fp16' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(half);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(half);
    size_t lossOutSize = 1 * 1 * sizeof(half);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 16384;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 28800;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 0;
    tilingData->defaultWeight = 0;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);
    ReadFile("./cross_entropy_loss_data/weight.bin", weightSize, weight, weightSize);

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持_f用l_zss占位

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp16_mean_ignore_index)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'fp16' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(half);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(half);
    size_t lossOutSize = 1 * 1 * sizeof(half);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 16384;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 28800;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = 1;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 0;
    tilingData->defaultWeight = 0;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);
    ReadFile("./cross_entropy_loss_data/weight.bin", weightSize, weight, weightSize);

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持_f用l_zss占位

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_mean_ignore_index)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'fp32' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(float);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(float);
    size_t lossOutSize = 1 * 1 * sizeof(float);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 32;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 4224 + 32;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = 1;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 0;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);
    ReadFile("./cross_entropy_loss_data/weight.bin", weightSize, weight, weightSize);

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_bf16_mean_no_weight)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'bf16' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(half);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(half);
    size_t lossOutSize = 1 * 1 * sizeof(half);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 16384;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 28800;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 1;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);

    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持_f用l_zss占位

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_mean_no_weight)
{
    system("cp -rf "
           "../../../../loss/cross_entropy_loss/tests/ut/op_kernel/cross_entropy_loss_data ./");
    system("chmod -R 755 ./cross_entropy_loss_data/");
    system("cd ./cross_entropy_loss_data/ && python3 gen_data.py 'fp32' '48' '4096' ");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 48 * 4096 * sizeof(float);
    size_t targetSize = 1 * 48 * sizeof(int64_t);
    size_t weightSize = 1 * 4096 * sizeof(float);
    size_t logProbOutSize = 48 * 4096 * sizeof(float);
    size_t lossOutSize = 1 * 1 * sizeof(float);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 48;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 4096;
    tilingData->frontCoreNum = 48;
    tilingData->frontBatchNum = 1;
    tilingData->tailCoreNum = 0;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 4096;
    tilingData->castTmpBufByte = 32;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 4224 + 32;
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = 4096;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = 4096;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = 4096;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 1;

    ReadFile("./cross_entropy_loss_data/input.bin", inputSize, input, inputSize);
    ReadFile("./cross_entropy_loss_data/target.bin", targetSize, target, targetSize);

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp16_mean_no_weight_big_shape)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 2 * 40960 * sizeof(half);
    size_t targetSize = 2 * sizeof(int64_t);
    size_t weightSize = 0 * sizeof(float);
    size_t logProbOutSize = 2 * 40960 * sizeof(half);
    size_t lossOutSize = 1 * sizeof(half);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 2;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 40960;
    tilingData->frontCoreNum = 2;
    tilingData->tailCoreNum = 0;
    tilingData->frontBatchNum = 1;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 23808;
    tilingData->castTmpBufByte = 95232;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 147104;
    tilingData->ubLoopNum = 1;
    tilingData->ubTailNum = 17152;
    tilingData->vecLoopNum = 2;
    tilingData->vecTailNum = 7424;
    tilingData->tailVecLoopNum = 2;
    tilingData->tailVecTailNum = 768;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = 0;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 1;

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_mean_no_weight_big_shape)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 2 * 81920 * sizeof(float);
    size_t targetSize = 2 * sizeof(int64_t);
    size_t weightSize = 0 * sizeof(float);
    size_t logProbOutSize = 2 * 81920 * sizeof(float);
    size_t lossOutSize = 1 * sizeof(float);
    size_t tilingSize = sizeof(CrossEntropyLossTilingData);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossOutSize);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbOutSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint32_t blockDim = 2;

    CrossEntropyLossTilingData* tilingData = reinterpret_cast<CrossEntropyLossTilingData*>(tiling);
    tilingData->targetNum = 81920;
    tilingData->frontCoreNum = 2;
    tilingData->tailCoreNum = 0;
    tilingData->frontBatchNum = 1;
    tilingData->tailBatchNum = 0;
    tilingData->inputUbSize = 48000;
    tilingData->castTmpBufByte = 32;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->totalTmpBufByte = 4256;
    tilingData->ubLoopNum = 1;
    tilingData->ubTailNum = 33920;
    tilingData->vecLoopNum = 5;
    tilingData->vecTailNum = 7040;
    tilingData->tailVecLoopNum = 4;
    tilingData->tailVecTailNum = 1152;
    tilingData->reduction = 1;
    tilingData->ignoreIndex = 0;
    tilingData->labelSmoothing = 0.0;
    tilingData->defaultWeight = 1;

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(cross_entropy_loss, blockDim, input, target, weight, loss, log_prob, loss, loss, workspace,
                tiling); // zloss和lseForZloss暂不支持

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Keep the small-shape tiling consistent with UbSplitTiling. In particular the
// FP32 path does not allocate a cast or probability scratch buffer.
static void SetExtremeTiling(CrossEntropyLossTilingData* tilingData, uint64_t batchNum, uint64_t targetNum,
                             uint32_t tilingKey, uint64_t reduction, float labelSmoothing)
{
    std::memset(tilingData, 0, sizeof(*tilingData));
    const bool isFp32 = tilingKey == 3;
    const uint64_t inputUbSize = isFp32 ? 8 : 16;
    const uint64_t inputUbByte = inputUbSize * (isFp32 ? sizeof(float) : sizeof(half));
    tilingData->targetNum = targetNum;
    tilingData->frontCoreNum = 1;
    tilingData->frontBatchNum = batchNum;
    tilingData->inputUbSize = inputUbSize;
    tilingData->castTmpBufByte = isFp32 ? 0 : inputUbByte * 2;
    tilingData->lnTmpBufSize = 8;
    tilingData->weightTmpBufSize = 8;
    tilingData->weight4SmoothingBufSize = 0;
    tilingData->totalTmpBufByte = 4256 + tilingData->castTmpBufByte + (isFp32 ? 0 : inputUbByte);
    tilingData->ubLoopNum = 0;
    tilingData->ubTailNum = targetNum;
    tilingData->vecLoopNum = 0;
    tilingData->vecTailNum = targetNum;
    tilingData->tailVecLoopNum = 0;
    tilingData->tailVecTailNum = targetNum;
    tilingData->reduction = reduction;
    tilingData->ignoreIndex = -100;
    tilingData->labelSmoothing = labelSmoothing;
    tilingData->defaultWeight = 1;
}

template <typename T>
static void CheckExtremeLogits(const std::vector<float>& values, const std::vector<int64_t>& targets,
                               uint32_t tilingKey, uint64_t reduction, float labelSmoothing, float tolerance)
{
    const uint64_t batchNum = targets.size();
    const uint64_t targetNum = values.size() / batchNum;
    ASSERT_EQ(values.size(), batchNum * targetNum);
    ASSERT_LE(targetNum, 16);
    ASSERT_LE(batchNum, 8);

    std::vector<T> inputs;
    inputs.reserve(values.size());
    for (float value : values) {
        inputs.push_back(static_cast<T>(value));
    }
    const size_t inputSize = inputs.size() * sizeof(T);
    const size_t targetSize = batchNum * sizeof(int64_t);
    const size_t weightSize = targetNum * sizeof(float);
    const size_t lossSize = batchNum * sizeof(T);
    const size_t tilingSize = sizeof(CrossEntropyLossTilingData);
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossSize);
    uint8_t* logProb = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(4096);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    std::memcpy(input, inputs.data(), inputSize);
    std::memcpy(target, targets.data(), targetSize);
    std::vector<float> weights(targetNum, 1.0f);
    std::memcpy(weight, weights.data(), weightSize);
    std::memset(workspace, 0, 4096);
    SetExtremeTiling(reinterpret_cast<CrossEntropyLossTilingData*>(tiling), batchNum, targetNum, tilingKey, reduction,
                     labelSmoothing);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (tilingKey == 1) {
        ICPU_SET_TILING_KEY(1);
    } else if (tilingKey == 2) {
        ICPU_SET_TILING_KEY(2);
    } else {
        ICPU_SET_TILING_KEY(3);
    }
    ICPU_RUN_KF(cross_entropy_loss, 1, input, target, weight, loss, logProb, loss, loss, workspace, tiling);

    const T* logProbs = reinterpret_cast<const T*>(logProb);
    const T* losses = reinterpret_cast<const T*>(loss);
    double totalLoss = 0.0;
    for (size_t row = 0; row < batchNum; ++row) {
        float rowMax = static_cast<float>(inputs[row * targetNum]);
        for (size_t col = 1; col < targetNum; ++col) {
            rowMax = std::max(rowMax, static_cast<float>(inputs[row * targetNum + col]));
        }
        double expSum = 0.0;
        for (size_t col = 0; col < targetNum; ++col) {
            expSum += std::exp(static_cast<double>(static_cast<float>(inputs[row * targetNum + col])) - rowMax);
        }
        const double logSum = std::log(expSum);
        double sumLogProb = 0.0;
        double targetLogProb = 0.0;
        for (size_t col = 0; col < targetNum; ++col) {
            const double ref = (static_cast<double>(static_cast<float>(inputs[row * targetNum + col])) - rowMax) -
                               logSum;
            const float actual = static_cast<float>(logProbs[row * targetNum + col]);
            EXPECT_TRUE(std::isfinite(actual)) << "row=" << row << ", col=" << col;
            if (ref < -1e30) {
                EXPECT_LT(actual, -1e30f) << "row=" << row << ", col=" << col;
            } else {
                const float roundedRef = static_cast<float>(T(static_cast<float>(ref)));
                EXPECT_NEAR(actual, roundedRef, tolerance) << "row=" << row << ", col=" << col;
            }
            sumLogProb += ref;
            if (col == static_cast<size_t>(targets[row])) {
                targetLogProb = ref;
            }
        }
        const double rowLoss = -(1.0 - labelSmoothing) * targetLogProb - labelSmoothing * sumLogProb / targetNum;
        totalLoss += rowLoss;
        if (reduction == 0) {
            EXPECT_TRUE(std::isfinite(static_cast<float>(losses[row])));
            EXPECT_NEAR(static_cast<float>(losses[row]), rowLoss, tolerance);
        }
    }
    if (reduction != 0) {
        const double ref = reduction == 1 ? totalLoss / batchNum : totalLoss;
        EXPECT_TRUE(std::isfinite(static_cast<float>(losses[0])));
        EXPECT_NEAR(static_cast<float>(losses[0]), ref, tolerance);
    }

    AscendC::GmFree(input);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(loss);
    AscendC::GmFree(logProb);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_extreme_logits)
{
    const float minFloat = std::numeric_limits<float>::lowest();
    // Includes multiple masked logits, and a row in which all logits equal -FLT_MAX.
    const std::vector<float> values = {0.0f,     minFloat, minFloat, 1.0f,     minFloat, minFloat,
                                       minFloat, minFloat, minFloat, minFloat, 0.0f,     minFloat};
    const std::vector<int64_t> targets = {3, 1, 2};
    CheckExtremeLogits<float>(values, targets, 3, 0, 0.0f, 1e-5f);
    CheckExtremeLogits<float>(values, targets, 3, 1, 0.0f, 1e-5f);
    CheckExtremeLogits<float>(values, targets, 3, 2, 0.0f, 1e-5f);
}

TEST_F(cross_entropy_loss_test, test_case_fp32_label_smoothing)
{
    const std::vector<float> values = {0.0f, -15.0f, 1.0f, 2.0f, 3.0f, 4.0f, -12.0f, 0.0f};
    const std::vector<int64_t> targets = {2, 1};
    for (uint64_t reduction = 0; reduction < 3; ++reduction) {
        CheckExtremeLogits<float>(values, targets, 3, reduction, 0.1f, 1e-4f);
    }
}

TEST_F(cross_entropy_loss_test, test_case_fp16_extreme_logits)
{
    const std::vector<float> values = {0.0f, -60000.0f, -60000.0f, 1.0f, -60000.0f, -60000.0f, -60000.0f, -60000.0f};
    CheckExtremeLogits<half>(values, {3, 0}, 2, 0, 0.0f, 1e-2f);
}

TEST_F(cross_entropy_loss_test, test_case_bf16_extreme_logits)
{
    const std::vector<float> values = {0.0f, -1e10f, -1e10f, 1.0f, -1e10f, -1e10f, -1e10f, -1e10f};
    CheckExtremeLogits<bfloat16_t>(values, {3, 0}, 1, 0, 0.0f, 2e-2f);
}
