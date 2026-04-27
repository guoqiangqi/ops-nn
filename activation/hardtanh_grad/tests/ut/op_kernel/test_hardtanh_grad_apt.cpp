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

#include "../../../op_kernel/hardtanh_grad_apt.cpp"
#include "../../../op_kernel/arch35/hardtanh_grad_tilingdata.h"
#include <cstdint>

using namespace std;
using namespace AscendC;
using namespace HardtanhGradOp;

extern "C" __global__ __aicore__ void hardtanh_grad(GM_ADDR result, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class hardtanh_grad_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "hardtanh_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "hardtanh_grad_test TearDown\n" << endl;
    }
};

TEST_F(hardtanh_grad_test, test_case_fp32_1)
{
    size_t inputNum = 256;
    size_t resultByteSize = inputNum * sizeof(float);
    size_t gradByteSize = inputNum * sizeof(float);
    size_t yByteSize = inputNum * sizeof(float);
    size_t tiling_data_size = sizeof(HardtanhGradTilingData);
    uint32_t blockDim = 1;

    uint8_t* result = (uint8_t*)AscendC::GmAlloc(resultByteSize);
    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    system("cp -r ../../../../activation/hardtanh_grad/tests/ut/op_kernel/hardtanh_grad_data ./");
    system("chmod -R 755 ./hardtanh_grad_data/");
    system("cd ./hardtanh_grad_data/ && rm -rf ./*bin");
    system("cd ./hardtanh_grad_data/ && python3 gen_data.py '(256)' float32 -1.0 1.0");

    char* path_ = get_current_dir_name();
    string path(path_);

    HardtanhGradTilingData* tilingDatafromBin = reinterpret_cast<HardtanhGradTilingData*>(tiling);
    
    tilingDatafromBin->baseTiling.dim0 = inputNum;
    tilingDatafromBin->baseTiling.coreNum = 1;
    tilingDatafromBin->baseTiling.ubFormer = 256;
    tilingDatafromBin->baseTiling.blockFormer = 1;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 0;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 0;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 0;
    tilingDatafromBin->baseTiling.elemNum = inputNum;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->minVal = -1.0f;
    tilingDatafromBin->maxVal = 1.0f;
    
    ReadFile(path + "/hardtanh_grad_data/input_result.bin", resultByteSize, result, resultByteSize);
    ReadFile(path + "/hardtanh_grad_data/input_grad.bin", gradByteSize, grad, gradByteSize);
    
    auto KernelHardtanhGrad = [](GM_ADDR result, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::hardtanh_grad<201, HardtanhGrad_TPL>(result, grad, y, workspace, tiling);
    };
    
    ICPU_SET_TILING_KEY(1003);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelHardtanhGrad, blockDim, result, grad, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/hardtanh_grad_data/output.bin", y, yByteSize);

    AscendC::GmFree(result);
    AscendC::GmFree(grad);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(hardtanh_grad_test, test_case_fp16_1)
{
    size_t inputNum = 256;
    size_t resultByteSize = inputNum * sizeof(half);
    size_t gradByteSize = inputNum * sizeof(half);
    size_t yByteSize = inputNum * sizeof(half);
    size_t tiling_data_size = sizeof(HardtanhGradTilingData);
    uint32_t blockDim = 1;

    uint8_t* result = (uint8_t*)AscendC::GmAlloc(resultByteSize);
    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    system("cp -r ../../../../activation/hardtanh_grad/tests/ut/op_kernel/hardtanh_grad_data ./");
    system("chmod -R 755 ./hardtanh_grad_data/");
    system("cd ./hardtanh_grad_data/ && rm -rf ./*bin");
    system("cd ./hardtanh_grad_data/ && python3 gen_data.py '(256)' float16 -1.0 1.0");

    char* path_ = get_current_dir_name();
    string path(path_);

    HardtanhGradTilingData* tilingDatafromBin = reinterpret_cast<HardtanhGradTilingData*>(tiling);
    
    tilingDatafromBin->baseTiling.dim0 = inputNum;
    tilingDatafromBin->baseTiling.coreNum = 1;
    tilingDatafromBin->baseTiling.ubFormer = 256;
    tilingDatafromBin->baseTiling.blockFormer = 1;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 0;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 0;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 0;
    tilingDatafromBin->baseTiling.elemNum = inputNum;
    tilingDatafromBin->baseTiling.scheMode = 0;
    tilingDatafromBin->minVal = -1.0f;
    tilingDatafromBin->maxVal = 1.0f;
    
    ReadFile(path + "/hardtanh_grad_data/input_result.bin", resultByteSize, result, resultByteSize);
    ReadFile(path + "/hardtanh_grad_data/input_grad.bin", gradByteSize, grad, gradByteSize);
    
    auto KernelHardtanhGrad = [](GM_ADDR result, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::hardtanh_grad<201, HardtanhGrad_TPL>(result, grad, y, workspace, tiling);
    };
    
    ICPU_SET_TILING_KEY(1001);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelHardtanhGrad, blockDim, result, grad, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/hardtanh_grad_data/output.bin", y, yByteSize);

    AscendC::GmFree(result);
    AscendC::GmFree(grad);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}