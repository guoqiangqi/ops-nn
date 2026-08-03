/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
// 用例1：float32 多核，4 核（1 big + 3 small），覆盖多核核间 offset 不重叠 +
//        big/small 两个分支 + 每核多 tile。shape=(40,205)=8200 元素。
//        核间覆盖：core0(big)[0,2056) / core1[2056,4104) / core2[4104,6152) / core3[6152,8200)
// ============================================================================
TEST_F(SquaredReluTest, test_float32_multicore)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./squared_relu_data", {"'(40, 205)'", "float32"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 8200;
    size_t inputByteSize = totalNum * sizeof(float);
    std::string xFile = "./squared_relu_data/float32_x_t_squared_relu.bin";
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x1, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(float);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(SquaredReluTilingData));

    // 3. 手动构造 TilingData（按 host tiling 逻辑：totalBlocks=1025, coreNum=4, tailBlockNum=1）
    //    big core: 2056 元素 = 1024+1024+8（3 tile）；small core: 2048 元素 = 1024+1024（2 tile）
    SquaredReluTilingData* tilingData = reinterpret_cast<SquaredReluTilingData*>(tl);
    tilingData->smallCoreDataNum = 2048;
    tilingData->bigCoreDataNum = 2056;
    tilingData->tileDataNum = 1024;
    tilingData->smallTailDataNum = 1024;
    tilingData->bigTailDataNum = 8;
    tilingData->finalSmallTileNum = 2;
    tilingData->finalBigTileNum = 3;
    tilingData->tailBlockNum = 1;
    tilingData->dataTypeId = 0;
    tilingData->inputNum = totalNum;

    // 4. 多核执行（blockDim=4，框架按 coreIdx 0..3 逐核 fork，共享同一份 GM）
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR w, GM_ADDR tl) { ::squared_relu<0>(x, y, w, tl); };
    ICPU_RUN_KF(kf, 4, x1, y, ws, tl);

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
// 用例2：float16 多核，2 核（整除，全 small core），每核 2 tile。shape=(64,128)=8192 元素。
// ============================================================================
TEST_F(SquaredReluTest, test_float16_multicore)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./squared_relu_data", {"'(64, 128)'", "float16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 8192;
    size_t inputByteSize = totalNum * sizeof(half);
    std::string xFile = "./squared_relu_data/float16_x_t_squared_relu.bin";
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x1, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(half);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(SquaredReluTilingData));

    // 3. 手动构造 TilingData（按 host tiling 逻辑：totalBlocks=512, coreNum=2, tailBlockNum=0）
    //    每个 small core：4096 元素 = 2048+2048（2 tile）
    SquaredReluTilingData* tilingData = reinterpret_cast<SquaredReluTilingData*>(tl);
    tilingData->smallCoreDataNum = 4096;
    tilingData->bigCoreDataNum = 0;
    tilingData->tileDataNum = 2048;
    tilingData->smallTailDataNum = 2048;
    tilingData->bigTailDataNum = 0;
    tilingData->finalSmallTileNum = 2;
    tilingData->finalBigTileNum = 0;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 1;
    tilingData->inputNum = totalNum;

    // 4. 多核执行（blockDim=2）
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR w, GM_ADDR tl) { ::squared_relu<1>(x, y, w, tl); };
    ICPU_RUN_KF(kf, 2, x1, y, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./squared_relu_data/float16_output_t_squared_relu.bin";
    WriteFile(outFile, y, outputByteSize);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./squared_relu_data", {"float16"});
}
