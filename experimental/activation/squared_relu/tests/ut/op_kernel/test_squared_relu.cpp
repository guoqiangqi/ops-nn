/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include <cstdint>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <string>
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#endif
#include "../../../op_kernel/squared_relu.cpp"
#include "../../../op_kernel/squared_relu_tiling_data.h"

using namespace std;

class SquaredReluTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment("experimental/activation/squared_relu/tests/ut/op_kernel/squared_relu_data",
                                        "squared_relu_data");
    }
    static void TearDownTestCase() {}
};

// ============================================================================
// float32 测试用例
// ============================================================================

TEST_F(SquaredReluTest, test_case_float32_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./squared_relu_data", {"'(256, 32)'", "float32"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(float);

    std::string xFile = "./squared_relu_data/float32_x_t_squared_relu.bin";
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x1, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(float);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(SquaredReluTilingData));

    // 3. 手动构造 TilingData
    SquaredReluTilingData* tilingData = reinterpret_cast<SquaredReluTilingData*>(tl);
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->finalBigTileNum = 0;
    tilingData->finalSmallTileNum = 4;
    tilingData->tileDataNum = 2048;
    tilingData->smallTailDataNum = 2048;
    tilingData->bigTailDataNum = 0;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 0;
    tilingData->inputNum = 8192;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR w, GM_ADDR tl) { ::squared_relu<0>(x, y, w, tl); };
    ICPU_RUN_KF(kf, 1, x1, y, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./squared_relu_data/float32_output_t_squared_relu.bin";
    WriteFile(outFile, y, outputByteSize);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./squared_relu_data", {"float32"});
}

// ============================================================================
// float16 测试用例
// ============================================================================

TEST_F(SquaredReluTest, test_case_float16_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./squared_relu_data", {"'(256, 32)'", "float16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(half);

    std::string xFile = "./squared_relu_data/float16_x_t_squared_relu.bin";
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x1, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(half);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(SquaredReluTilingData));

    // 3. 手动构造 TilingData
    // float16: 2B/elem, tileDataNum=4096, blockDim=1
    SquaredReluTilingData* tilingData = reinterpret_cast<SquaredReluTilingData*>(tl);
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->finalBigTileNum = 0;
    tilingData->finalSmallTileNum = 2;
    tilingData->tileDataNum = 4096;
    tilingData->smallTailDataNum = 4096;
    tilingData->bigTailDataNum = 0;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 1;
    tilingData->inputNum = 8192;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // float16: schMode=1 → if constexpr 分支 → KernelSquaredRelu<half>
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR w, GM_ADDR tl) { ::squared_relu<1>(x, y, w, tl); };
    ICPU_RUN_KF(kf, 1, x1, y, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./squared_relu_data/float16_output_t_squared_relu.bin";
    WriteFile(outFile, y, outputByteSize);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./squared_relu_data", {"float16"});
}
