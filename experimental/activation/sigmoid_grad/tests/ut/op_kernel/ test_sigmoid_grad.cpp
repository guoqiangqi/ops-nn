/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_sigmoid_grad_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void sigmoid_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling);
class sigmoid_grad_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "sigmoid_grad SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sigmoid_grad TearDown\n" << endl;
    }
};

TEST_F(sigmoid_grad_test, test_sigmoid_grad_float_0)
{
    system(
        "cp -rf "
        "../../../../experimental/activation/sigmoid_grad/tests/ut/op_kernel/sigmoid_grad_data ./");
    system("chmod -R 755 ./sigmoid_grad_data/");
    system("cd ./sigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float32'");
    size_t M = 2;
    size_t N = 4;

    size_t xFileSize = M * N * sizeof(float);

    size_t yFileSize = M * N * sizeof(float);

    size_t zFileSize = M * N * sizeof(float);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);

    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zFileSize);

    uint64_t tilingKey = 2;
    uint32_t blockDim = 1;
    size_t workspaceFileSize = 16781184;
    size_t tilingDataSize = sizeof(SigmoidGradTilingDataTest) + 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    std::string xFileName = "./sigmoid_grad_data/float32_input_sigmoid_grad_x.bin";
    std::string yFileName = "./sigmoid_grad_data/float32_input_sigmoid_grad_y.bin";

    ReadFile(xFileName, xFileSize, x, xFileSize);
    ReadFile(yFileName, yFileSize, y, yFileSize);

    SigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->elementNum = 8;
    tilingDatafromBin->needCoreNum = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(sigmoid_grad, blockDim, x, y, z, workspace, (uint8_t*)tilingDatafromBin);
    std::string zFileName = "./sigmoid_grad_data/float32_output_sigmoid_grad.bin";
    WriteFile(zFileName, z, zFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    system("cd ./sigmoid_grad_data/ && python3 compare_data.py 'float32'");
}

TEST_F(sigmoid_grad_test, test_sigmoid_grad_float16_1)
{
    system(
        "cp -rf "
        "../../../../experimental/activation/sigmoid_grad/tests/ut/op_kernel/sigmoid_grad_data ./");
    system("chmod -R 755 ./sigmoid_grad_data/");
    system("cd ./sigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'float16'");
    size_t M = 2;
    size_t N = 4;

    size_t xFileSize = M * N * sizeof(half);

    size_t yFileSize = M * N * sizeof(half);

    size_t zFileSize = M * N * sizeof(half);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);

    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zFileSize);

    uint64_t tilingKey = 1;
    uint32_t blockDim = 1;
    size_t workspaceFileSize = 16781184;
    size_t tilingDataSize = sizeof(SigmoidGradTilingDataTest) + 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    std::string xFileName = "./sigmoid_grad_data/float16_input_sigmoid_grad_x.bin";
    std::string yFileName = "./sigmoid_grad_data/float16_input_sigmoid_grad_y.bin";

    ReadFile(xFileName, xFileSize, x, xFileSize);
    ReadFile(yFileName, yFileSize, y, yFileSize);

    SigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->elementNum = 8;
    tilingDatafromBin->needCoreNum = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(sigmoid_grad, blockDim, x, y, z, workspace, (uint8_t*)tilingDatafromBin);
    std::string zFileName = "./sigmoid_grad_data/float16_output_sigmoid_grad.bin";
    WriteFile(zFileName, z, zFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    system("cd ./sigmoid_grad_data/ && python3 compare_data.py 'float16'");
}

TEST_F(sigmoid_grad_test, test_sigmoid_grad_bfloat16_2)
{
    system(
        "cp -rf "
        "../../../../experimental/activation/sigmoid_grad/tests/ut/op_kernel/sigmoid_grad_data ./");
    system("chmod -R 755 ./sigmoid_grad_data/");
    system("cd ./sigmoid_grad_data/ && python3 gen_data.py '(2, 4)' '(2, 4)' 'bfloat16_t'");
    size_t M = 2;
    size_t N = 4;

    size_t xFileSize = M * N * sizeof(bfloat16_t);

    size_t yFileSize = M * N * sizeof(bfloat16_t);

    size_t zFileSize = M * N * sizeof(bfloat16_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);

    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zFileSize);

    uint64_t tilingKey = 3;
    uint32_t blockDim = 1;
    size_t workspaceFileSize = 16781184;
    size_t tilingDataSize = sizeof(SigmoidGradTilingDataTest) + 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    std::string xFileName = "./sigmoid_grad_data/bfloat16_t_input_sigmoid_grad_x.bin";
    std::string yFileName = "./sigmoid_grad_data/bfloat16_t_input_sigmoid_grad_y.bin";

    ReadFile(xFileName, xFileSize, x, xFileSize);
    ReadFile(yFileName, yFileSize, y, yFileSize);

    SigmoidGradTilingDataTest* tilingDatafromBin = reinterpret_cast<SigmoidGradTilingDataTest*>(tiling);
    tilingDatafromBin->elementNum = 8;
    tilingDatafromBin->needCoreNum = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(sigmoid_grad, blockDim, x, y, z, workspace, (uint8_t*)tilingDatafromBin);
    std::string zFileName = "./sigmoid_grad_data/bfloat16_t_output_sigmoid_grad.bin";
    WriteFile(zFileName, z, zFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    system("cd ./sigmoid_grad_data/ && python3 compare_data.py 'bfloat16_t'");
}