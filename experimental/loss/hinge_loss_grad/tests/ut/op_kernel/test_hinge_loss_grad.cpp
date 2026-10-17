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
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "../../../op_kernel/hinge_loss_grad_tiling_data.h"

extern "C" __global__ __aicore__ void hinge_loss_grad(GM_ADDR predict, GM_ADDR target, GM_ADDR gradOutput,
                                                      GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

// UT_TEST_DTYPE_ID 与 CMakeLists 中 -DDTYPE_PREDICT 的实例化类型须一致：
// 0=float(float32), 1=half(float16), 2=bfloat16_t(bfloat16)
#ifndef UT_TEST_DTYPE_ID
#define UT_TEST_DTYPE_ID 0
#endif

class HingeLossGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment("experimental/loss/hinge_loss_grad/tests/ut/op_kernel/hinge_loss_grad_data",
                                        "hinge_loss_grad_data");
    }
    static void TearDownTestCase() {}
};

// 单核跑一轮：gen_data 生成输入与 golden → 执行 kernel → compare_data 比对。
// 尾块长度 totalNum % tileDataNum 可为任意值，非 64 对齐时覆盖比较窗口补齐路径。
static void RunHingeLossGradCase(const string& dtype, size_t typeSize, uint32_t totalNum, const string& shapeStr,
                                 uint32_t tileDataNum)
{
    kernel_ut::RunGenData("./hinge_loss_grad_data", {shapeStr, dtype});

    size_t byteSize = totalNum * typeSize;
    string prefix = "./hinge_loss_grad_data/" + dtype;

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(byteSize);
    ReadFile(prefix + "_predict_t_hinge_loss_grad.bin", byteSize, x1, byteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(byteSize);
    ReadFile(prefix + "_target_t_hinge_loss_grad.bin", byteSize, x2, byteSize);
    uint8_t* x3 = (uint8_t*)AscendC::GmAlloc(byteSize);
    ReadFile(prefix + "_grad_output_t_hinge_loss_grad.bin", byteSize, x3, byteSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(HingeLossGradTilingData));

    uint32_t tileNum = (totalNum + tileDataNum - 1) / tileDataNum;
    HingeLossGradTilingData* tilingData = reinterpret_cast<HingeLossGradTilingData*>(tl);
    tilingData->smallCoreDataNum = totalNum;
    tilingData->bigCoreDataNum = 0;
    tilingData->tileDataNum = tileDataNum;
    tilingData->smallTailDataNum = totalNum - (tileNum - 1) * tileDataNum;
    tilingData->bigTailDataNum = 0;
    tilingData->finalSmallTileNum = tileNum;
    tilingData->finalBigTileNum = 0;
    tilingData->tailBlockNum = 0;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR p, GM_ADDR t, GM_ADDR go, GM_ADDR gi, GM_ADDR w, GM_ADDR til) {
        ::hinge_loss_grad(p, t, go, gi, w, til);
    };
    ICPU_RUN_KF(kf, 1, x1, x2, x3, y, ws, tl);

    WriteFile(prefix + "_output_grad_input_t_hinge_loss_grad.bin", y, byteSize);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)x3);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./hinge_loss_grad_data", {dtype});
}

#if UT_TEST_DTYPE_ID == 0
// ============================================================================
// float32 测试用例（数据含 issue 6730 的紧邻阈值 margin 边界样本）
// ============================================================================

TEST_F(HingeLossGradTest, test_case_float32_1)
{
    RunHingeLossGradCase("float32", sizeof(float), 256 * 32, "'(256, 32)'", 2048);
}

// 8205 = 4 * 2048 + 13：尾块 13 非 64 对齐，覆盖比较窗口补齐路径
TEST_F(HingeLossGradTest, test_case_float32_2)
{
    RunHingeLossGradCase("float32", sizeof(float), 8205, "'(8205)'", 2048);
}
#elif UT_TEST_DTYPE_ID == 1
// ============================================================================
// float16 测试用例
// ============================================================================

TEST_F(HingeLossGradTest, test_case_float16_1) { RunHingeLossGradCase("float16", 2, 8205, "'(8205)'", 2048); }
#elif UT_TEST_DTYPE_ID == 2
// ============================================================================
// bfloat16 测试用例
// ============================================================================

TEST_F(HingeLossGradTest, test_case_bfloat16_1) { RunHingeLossGradCase("bfloat16", 2, 8205, "'(8205)'", 2048); }
#endif
