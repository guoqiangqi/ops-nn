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
#include "../../../op_kernel/re_lu_grad.cpp"
#include "../../../op_kernel/re_lu_grad_tiling_data.h"

using namespace std;

class ReLUGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment(
            "experimental/activation/re_lu_grad/tests/ut/op_kernel/re_lu_grad_data",
            "re_lu_grad_data");
    }
    static void TearDownTestCase() {}
};

// ============================================================================
// float32 测试用例
// ============================================================================

TEST_F(ReLUGradTest, test_case_float32_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./re_lu_grad_data", {"'(256, 32)'", "float32"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(float);

    std::string xFile = "./re_lu_grad_data/float32_x_t_re_lu_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string yFile = "./re_lu_grad_data/float32_y_t_re_lu_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(yFile, inputByteSize, y, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(float);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReLUGradTilingData));

    // 3. 手动构造 TilingData（blockDim=1，单核处理全部数据）
    ReLUGradTilingData* tilingData = reinterpret_cast<ReLUGradTilingData*>(tl);
    tilingData->totalLength = 8192;
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 2048;
    tilingData->smallCoreTailDataNum = 2048;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = 4;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) {
        ::re_lu_grad<0>(x, y, z, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./re_lu_grad_data/float32_output_z_t_re_lu_grad.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./re_lu_grad_data", {"float32"});
}

// ============================================================================
// float16 测试用例
// ============================================================================

TEST_F(ReLUGradTest, test_case_float16_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./re_lu_grad_data", {"'(256, 32)'", "float16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(half);

    std::string xFile = "./re_lu_grad_data/float16_x_t_re_lu_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string yFile = "./re_lu_grad_data/float16_y_t_re_lu_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(yFile, inputByteSize, y, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(half);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReLUGradTilingData));

    // 3. 手动构造 TilingData（blockDim=1，单核处理全部数据）
    ReLUGradTilingData* tilingData = reinterpret_cast<ReLUGradTilingData*>(tl);
    tilingData->totalLength = 8192;
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 4096;
    tilingData->smallCoreTailDataNum = 4096;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = 2;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) {
        ::re_lu_grad<1>(x, y, z, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./re_lu_grad_data/float16_output_z_t_re_lu_grad.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./re_lu_grad_data", {"float16"});
}

// ============================================================================
// bfloat16 测试用例
// ============================================================================

TEST_F(ReLUGradTest, test_case_bfloat16_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./re_lu_grad_data", {"'(256, 32)'", "bfloat16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(bfloat16_t);

    std::string xFile = "./re_lu_grad_data/bfloat16_x_t_re_lu_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string yFile = "./re_lu_grad_data/bfloat16_y_t_re_lu_grad.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(yFile, inputByteSize, y, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(bfloat16_t);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReLUGradTilingData));

    // 3. 手动构造 TilingData（blockDim=1，单核处理全部数据）
    ReLUGradTilingData* tilingData = reinterpret_cast<ReLUGradTilingData*>(tl);
    tilingData->totalLength = 8192;
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 2048;
    tilingData->smallCoreTailDataNum = 2048;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = 4;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) {
        ::re_lu_grad<2>(x, y, z, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./re_lu_grad_data/bfloat16_output_z_t_re_lu_grad.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./re_lu_grad_data", {"bfloat16"});
}
