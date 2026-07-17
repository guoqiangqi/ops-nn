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
 * \file test_selu_grad.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#endif

#include "../../../op_kernel/selu_grad.cpp"

using namespace std;

extern "C" __global__ __aicore__ void selu_grad(
    GM_ADDR gradients, GM_ADDR outputs, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class SeluGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "selu_grad_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./selu_grad_data/");
    }
    static void TearDownTestCase() { std::cout << "selu_grad_test TearDown" << std::endl; }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SeluGradTest::rootPath = "../../../../";
const std::string SeluGradTest::dataPath =
    rootPath + "experimental/activation/selu_grad/tests/ut/op_kernel/selu_grad_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(SeluGradTest, test_case_float32)
{
    uint32_t blockDim = 1;
    uint32_t dataCount = 256;
    system("cd ./selu_grad_data/ && python3 gen_data.py '(256,)' 'float32'");

    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);
    std::string gradFileName = "./selu_grad_data/float32_input_gradients_selu_grad.bin";
    std::string outFileName = "./selu_grad_data/float32_input_outputs_selu_grad.bin";

    uint8_t* gradients = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* outputs = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(gradFileName, inputByteSize, gradients, inputByteSize);
    ReadFile(outFileName, inputByteSize, outputs, inputByteSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SeluGradTilingData));

    SeluGradTilingData* tilingData = reinterpret_cast<SeluGradTilingData*>(tiling);
    tilingData->coreNum = 1;
    tilingData->bufferNum = 1;
    tilingData->tailElems = 0;
    tilingData->epochs = 1;
    tilingData->epochsForLastCore = 1;
    tilingData->coreLength = dataCount;
    tilingData->tileLength = dataCount;
    tilingData->tailTileLength = 0;
    tilingData->tailTileLengthForLastCore = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = selu_grad<SELUGRAD_TPL_SCH_MODE_1>;
    ICPU_RUN_KF(func, blockDim, gradients, outputs, y, workspace, (uint8_t*)(tilingData));

    std::string outputFileName = "./selu_grad_data/float32_output_y_selu_grad.bin";
    WriteFile(outputFileName, y, outputByteSize);

    AscendC::GmFree((void*)(gradients));
    AscendC::GmFree((void*)(outputs));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./selu_grad_data/ && python3 compare_data.py 'float32'");
}
