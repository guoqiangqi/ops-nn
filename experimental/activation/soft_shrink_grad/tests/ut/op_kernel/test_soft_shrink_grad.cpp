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
 * \file test_soft_shrink_grad.cpp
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

#include "../../../op_kernel/soft_shrink_grad.cpp"

using namespace std;

extern "C" __global__ __aicore__ void soft_shrink_grad(
    GM_ADDR input_grad, GM_ADDR input_x, GM_ADDR output_y, GM_ADDR workspace, GM_ADDR tiling);

class SoftShrinkGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "soft_shrink_grad_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./soft_shrink_grad_data/");
    }
    static void TearDownTestCase() { std::cout << "soft_shrink_grad_test TearDown" << std::endl; }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SoftShrinkGradTest::rootPath = "../../../../";
const std::string SoftShrinkGradTest::dataPath =
    rootPath + "experimental/activation/softshrink_grad/tests/ut/op_kernel/soft_shrink_grad_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(SoftShrinkGradTest, test_case_float32)
{
    uint32_t blockDim = 1;
    uint32_t dataCount = 256;
    system("cd ./soft_shrink_grad_data/ && python3 gen_data.py '(256,)' 'float32'");

    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);
    std::string gradFileName = "./soft_shrink_grad_data/float32_input_grad_soft_shrink_grad.bin";
    std::string xFileName = "./soft_shrink_grad_data/float32_input_x_soft_shrink_grad.bin";

    uint8_t* inputGrad = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* inputX = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(gradFileName, inputByteSize, inputGrad, inputByteSize);
    ReadFile(xFileName, inputByteSize, inputX, inputByteSize);

    uint8_t* outputY = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SoftshrinkGradTilingData));

    SoftshrinkGradTilingData* tilingData = reinterpret_cast<SoftshrinkGradTilingData*>(tiling);
    tilingData->coreNum = 1;
    tilingData->bufferNum = 1;
    tilingData->tailElems = 0;
    tilingData->epochs = 1;
    tilingData->epochsForLastCore = 1;
    tilingData->coreLength = dataCount;
    tilingData->tileLength = dataCount;
    tilingData->tailTileLength = 0;
    tilingData->tailTileLengthForLastCore = 0;
    tilingData->lambd = 0.5f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = soft_shrink_grad<SOFTSHRINKGRAD_TPL_SCH_MODE_1>;
    ICPU_RUN_KF(func, blockDim, inputGrad, inputX, outputY, workspace, (uint8_t*)(tilingData));

    std::string outputFileName = "./soft_shrink_grad_data/float32_output_y_soft_shrink_grad.bin";
    WriteFile(outputFileName, outputY, outputByteSize);

    AscendC::GmFree((void*)(inputGrad));
    AscendC::GmFree((void*)(inputX));
    AscendC::GmFree((void*)(outputY));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./soft_shrink_grad_data/ && python3 compare_data.py 'float32'");
}
