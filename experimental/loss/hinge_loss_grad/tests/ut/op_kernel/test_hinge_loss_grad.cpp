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
#include "../../../op_kernel/hinge_loss_grad.h"

extern "C" __global__ __aicore__ void hinge_loss_grad(GM_ADDR predict, GM_ADDR target, GM_ADDR gradOutput,
                                                      GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

// 同一默认 UT 目标编译并执行三种 dtype，不依赖手工切换编译宏。
template <typename T>
__global__ __aicore__ void HingeLossGradUt(GM_ADDR predict, GM_ADDR target, GM_ADDR gradOutput,
                                        GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HingeLossGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(HingeLossGradTilingData, tilingData, tiling);
    NsHingeLossGrad::HingeLossGrad<T> op;
    op.Init(predict, target, gradOutput, gradInput, &tilingData);
    op.Process();
}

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
template <typename T>
static void RunHingeLossGradCase(const string& dtype, uint32_t totalNum, const string& shapeStr,
                                 uint32_t tileDataNum)
{
    ASSERT_TRUE(kernel_ut::RunGenData("./hinge_loss_grad_data", {shapeStr, dtype}));

    size_t byteSize = totalNum * sizeof(T);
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
        if constexpr (std::is_same_v<T, float>) {
            ::hinge_loss_grad(p, t, go, gi, w, til);
        } else {
            HingeLossGradUt<T>(p, t, go, gi, w, til);
        }
    };
    ICPU_RUN_KF(kf, 1, x1, x2, x3, y, ws, tl);

    WriteFile(prefix + "_output_grad_input_t_hinge_loss_grad.bin", y, byteSize);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)x3);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    ASSERT_TRUE(kernel_ut::RunCompareData("./hinge_loss_grad_data", {dtype}));
}

// ============================================================================
// float32 测试用例（数据含 issue 6730 的紧邻阈值 margin 边界样本）
// ============================================================================

TEST_F(HingeLossGradTest, test_case_float32_1)
{
    RunHingeLossGradCase<float>("float32", 256 * 32, "'(256, 32)'", 2048);
}

// 8205 = 4 * 2048 + 13：尾块 13 非 64 对齐，覆盖比较窗口补齐路径
TEST_F(HingeLossGradTest, test_case_float32_2)
{
    RunHingeLossGradCase<float>("float32", 8205, "'(8205)'", 2048);
}

// 生产 tiling 的 4360 元素扩容为 4416 个 float，mask 分配 576B。
// 分别覆盖两个完整 tile，以及两个完整 tile 后的 13 元素尾块。
TEST_F(HingeLossGradTest, test_case_float32_production_tile)
{
    RunHingeLossGradCase<float>("float32", 8720, "'(8720)'", 4360);
}

TEST_F(HingeLossGradTest, test_case_float32_production_tile_tail)
{
    RunHingeLossGradCase<float>("float32", 8733, "'(8733)'", 4360);
}

// ============================================================================
// float16 测试用例
// ============================================================================

TEST_F(HingeLossGradTest, test_case_float16_1)
{
    RunHingeLossGradCase<half>("float16", 8205, "'(8205)'", 2048);
}

// ============================================================================
// bfloat16 测试用例
// ============================================================================

TEST_F(HingeLossGradTest, test_case_bfloat16_1)
{
    RunHingeLossGradCase<bfloat16_t>("bfloat16", 8205, "'(8205)'", 2048);
}
