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
 * \file test_sigmoid_grad.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "../../../op_kernel/sigmoid_grad.cpp"

using namespace std;

extern "C" __global__ __aicore__ void sigmoid_grad(GM_ADDR y, GM_ADDR x, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

class SigmoidGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "sigmoid_grad_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./sigmoid_grad_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "sigmoid_grad_test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SigmoidGradTest::rootPath = "../../../../";
const std::string SigmoidGradTest::dataPath = rootPath + "experimental/activation/sigmoid_grad/tests/ut/op_kernel/sigmoid_grad_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(SigmoidGradTest, test_case_float16_1)
{
    uint32_t blockDim = 1;
    system("cd ./sigmoid_grad_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    uint32_t dataCount = 128 * 64;
    size_t inputCondByteSize = dataCount * sizeof(uint8_t);
    size_t inputByteSize = dataCount * sizeof(half);

    std::string y_fileName = "./sigmoid_grad_data/float16_input1_t_sigmoid_grad.bin";
    std::string x_fileName = "./sigmoid_grad_data/float16_input2_t_sigmoid_grad.bin";

    uint8_t* y_input = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(y_fileName, inputByteSize, y_input, inputByteSize);
    ReadFile(x_fileName, inputByteSize, x, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(half);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SigmoidGradTilingData));

    SigmoidGradTilingData* tilingData = reinterpret_cast<SigmoidGradTilingData*>(tiling);

    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8208;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = 11760;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8208;
    tilingData->tailBlockNum = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = sigmoid_grad<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, y_input, x, output, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./sigmoid_grad_data/float16_output_t_sigmoid_grad.bin";
    WriteFile(fileName, output, outputByteSize);

    AscendC::GmFree((void*)(y_input));
    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(output));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./sigmoid_grad_data/ && python3 compare_data.py 'float16'");
}