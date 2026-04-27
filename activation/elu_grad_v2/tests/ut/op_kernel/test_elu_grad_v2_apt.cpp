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
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void elu_grad_v2(GM_ADDR grads, GM_ADDR activations, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

struct EleBaseTilingData {
    uint64_t totalElementNum;
    uint64_t blockNum;
    uint64_t ubSize;
    uint64_t scheMode;
    uint64_t ubFormerNum;
    uint64_t ubTailNum;
    uint64_t ubLoopOfFormerBlock;
    uint64_t ubLoopOfTailBlock;
    uint64_t ubTailOfFormerBlock;
    uint64_t ubTailOfTailBlock;
};

struct EluGradV2TilingData {
    EleBaseTilingData baseTiling;
    float negcoef;
    float scale;
    float inputScale;
    uint32_t alignHolder;
};

class elu_grad_v2_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad_v2_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "elu_grad_v2_test TearDown\n" << endl;
    }
};

TEST_F(elu_grad_v2_test, test_case_fp32_is_result_1)
{
    size_t gradsByteSize = 10 * sizeof(float);
    size_t activationsByteSize = 10 * sizeof(float);
    size_t yByteSize = 10 * sizeof(float);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsByteSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && rm -rf ./*bin");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(10)' 1.0 1.0 1.0 True float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalElementNum = 10;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubSize = 256;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->baseTiling.ubFormerNum = 256;
    tilingDatafromBin->baseTiling.ubTailNum = 256;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 1;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 10;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 10;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ReadFile(path + "/elu_grad_v2_data/input_grads.bin", gradsByteSize, grads, gradsByteSize);
    ReadFile(path + "/elu_grad_v2_data/input_activations.bin", activationsByteSize, activations, activationsByteSize);
    ICPU_SET_TILING_KEY(1003);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/elu_grad_v2_data/output.bin", y, yByteSize);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp32_is_result_2)
{
    size_t gradsByteSize = 12 * 4 * sizeof(float);
    size_t activationsByteSize = 12 * 4 * sizeof(float);
    size_t yByteSize = 12 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsByteSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && rm -rf ./*bin");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(12, 4)' 1.0 1.0 1.0 True float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalElementNum = 12 * 4;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubSize = 2048;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->baseTiling.ubFormerNum = 2048;
    tilingDatafromBin->baseTiling.ubTailNum = 2048;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 1;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 12 * 4;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 12 * 4;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ReadFile(path + "/elu_grad_v2_data/input_grads.bin", gradsByteSize, grads, gradsByteSize);
    ReadFile(path + "/elu_grad_v2_data/input_activations.bin", activationsByteSize, activations, activationsByteSize);
    ICPU_SET_TILING_KEY(1003);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/elu_grad_v2_data/output.bin", y, yByteSize);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp16_is_result_1)
{
    size_t gradsByteSize = 2 * 32 * sizeof(uint16_t);
    size_t activationsByteSize = 2 * 32 * sizeof(uint16_t);
    size_t yByteSize = 2 * 32 * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsByteSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && rm -rf ./*bin");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(2, 32)' 1.0 1.0 1.0 True float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalElementNum = 2 * 32;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubSize = 2048;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->baseTiling.ubFormerNum = 2048;
    tilingDatafromBin->baseTiling.ubTailNum = 2048;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 1;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 2 * 32;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 2 * 32;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ReadFile(path + "/elu_grad_v2_data/input_grads.bin", gradsByteSize, grads, gradsByteSize);
    ReadFile(path + "/elu_grad_v2_data/input_activations.bin", activationsByteSize, activations, activationsByteSize);
    ICPU_SET_TILING_KEY(1001);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/elu_grad_v2_data/output.bin", y, yByteSize);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(elu_grad_v2_test, test_case_fp32_no_result_1)
{
    size_t gradsByteSize = 10 * sizeof(float);
    size_t activationsByteSize = 10 * sizeof(float);
    size_t yByteSize = 10 * sizeof(float);
    size_t tiling_data_size = sizeof(EluGradV2TilingData);

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(gradsByteSize);
    uint8_t* activations = (uint8_t*)AscendC::GmAlloc(activationsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/elu_grad_v2/tests/ut/op_kernel/elu_grad_v2_data ./");
    system("chmod -R 755 ./elu_grad_v2_data/");
    system("cd ./elu_grad_v2_data/ && rm -rf ./*bin");
    system("cd ./elu_grad_v2_data/ && python3 gen_data.py '(10)' 1.0 1.0 1.0 False float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    EluGradV2TilingData* tilingDatafromBin = reinterpret_cast<EluGradV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.totalElementNum = 10;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubSize = 256;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->baseTiling.ubFormerNum = 256;
    tilingDatafromBin->baseTiling.ubTailNum = 256;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 1;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 10;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 10;
    tilingDatafromBin->negcoef = 1.0;
    tilingDatafromBin->scale = 1.0;
    tilingDatafromBin->inputScale = 1.0;

    ReadFile(path + "/elu_grad_v2_data/input_grads.bin", gradsByteSize, grads, gradsByteSize);
    ReadFile(path + "/elu_grad_v2_data/input_activations.bin", activationsByteSize, activations, activationsByteSize);
    ICPU_SET_TILING_KEY(1006);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(elu_grad_v2, blockDim, grads, activations, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/elu_grad_v2_data/output.bin", y, yByteSize);

    AscendC::GmFree(grads);
    AscendC::GmFree(activations);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}