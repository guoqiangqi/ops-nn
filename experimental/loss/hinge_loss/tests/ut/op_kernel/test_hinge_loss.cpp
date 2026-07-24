/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <string>
#include "gtest/gtest.h"
#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#endif
#include "../../../op_kernel/hinge_loss_tiling_data.h"

extern "C" __global__ __aicore__ void hinge_loss(GM_ADDR predict, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace,
                                                 GM_ADDR tiling);

class HingeLossTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment("experimental/loss/hinge_loss/tests/ut/op_kernel/hinge_loss_data",
                                        "hinge_loss_data");
    }
};

TEST_F(HingeLossTest, float32_margin_positive_zero_and_negative)
{
    ASSERT_TRUE(kernel_ut::RunGenData("./hinge_loss_data", {"'(256, 32)'", "float32"}));
    constexpr uint32_t count = 256 * 32;
    const size_t bytes = count * sizeof(float);
    uint8_t* predict = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* target = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* loss = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HingeLossTilingData)));
    size_t predictBytes = bytes;
    size_t targetBytes = bytes;
    ASSERT_TRUE(ReadFile("./hinge_loss_data/float32_predict_t_hinge_loss.bin", predictBytes, predict, bytes));
    ASSERT_TRUE(ReadFile("./hinge_loss_data/float32_target_t_hinge_loss.bin", targetBytes, target, bytes));
    ASSERT_EQ(predictBytes, bytes);
    ASSERT_EQ(targetBytes, bytes);
    auto* data = reinterpret_cast<HingeLossTilingData*>(tiling);
    data->smallCoreDataNum = count;
    data->tileDataNum = 2048;
    data->smallTailDataNum = 2048;
    data->finalSmallTileNum = 4;
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernel = [](GM_ADDR p, GM_ADDR t, GM_ADDR l, GM_ADDR w, GM_ADDR td) { ::hinge_loss(p, t, l, w, td); };
    ICPU_RUN_KF(kernel, 1, predict, target, loss, workspace, tiling);
    WriteFile("./hinge_loss_data/float32_output_loss_t_hinge_loss.bin", loss, bytes);
    AscendC::GmFree(predict);
    AscendC::GmFree(target);
    AscendC::GmFree(loss);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    ASSERT_TRUE(kernel_ut::RunCompareData("./hinge_loss_data", {"float32"}));
}

TEST_F(HingeLossTest, float32_uneven_multicore_with_tail_tile)
{
    ASSERT_TRUE(kernel_ut::RunGenData("./hinge_loss_data", {"'(1, 8193)'", "float32"}));
    constexpr uint32_t count = 8193;
    const size_t bytes = count * sizeof(float);
    uint8_t* predict = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* target = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* loss = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HingeLossTilingData)));
    size_t predictBytes = bytes;
    size_t targetBytes = bytes;
    ASSERT_TRUE(ReadFile("./hinge_loss_data/float32_predict_t_hinge_loss.bin", predictBytes, predict, bytes));
    ASSERT_TRUE(ReadFile("./hinge_loss_data/float32_target_t_hinge_loss.bin", targetBytes, target, bytes));
    ASSERT_EQ(predictBytes, bytes);
    ASSERT_EQ(targetBytes, bytes);
    auto* data = reinterpret_cast<HingeLossTilingData*>(tiling);
    data->smallCoreDataNum = 2048;
    data->bigCoreDataNum = 2049;
    data->finalBigTileNum = 2;
    data->finalSmallTileNum = 1;
    data->tileDataNum = 2048;
    data->smallTailDataNum = 2048;
    data->bigTailDataNum = 1;
    data->tailBlockNum = 1;
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernel = [](GM_ADDR p, GM_ADDR t, GM_ADDR l, GM_ADDR w, GM_ADDR td) { ::hinge_loss(p, t, l, w, td); };
    ICPU_RUN_KF(kernel, 4, predict, target, loss, workspace, tiling);
    WriteFile("./hinge_loss_data/float32_output_loss_t_hinge_loss.bin", loss, bytes);
    AscendC::GmFree(predict);
    AscendC::GmFree(target);
    AscendC::GmFree(loss);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    ASSERT_TRUE(kernel_ut::RunCompareData("./hinge_loss_data", {"float32"}));
}
