/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>

#include "tikicpulib.h"
#include "../../../op_kernel/max_pool3_d.cpp"
#include "../../../op_kernel/max_pool3_d_tiling_data.h"

namespace {
constexpr size_t WORKSPACE_SIZE = sizeof(MaxPool3DTilingData);

class MaxPool3DKernelTest : public testing::Test {};

TEST_F(MaxPool3DKernelTest, SmokeRunFloat32)
{
    constexpr size_t inputCount = 8;
    constexpr size_t outputCount = 1;

    auto* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputCount * sizeof(float)));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputCount * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(MaxPool3DTilingData)));

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    auto* tilingData = reinterpret_cast<MaxPool3DTilingData*>(tiling);
    tilingData->totalOut = 1;
    tilingData->normalCoreOut = 1;
    tilingData->n = 1;
    tilingData->inD = 2;
    tilingData->inH = 2;
    tilingData->inW = 2;
    tilingData->c = 1;
    tilingData->outD = 1;
    tilingData->outH = 1;
    tilingData->outW = 1;
    tilingData->kD = 2;
    tilingData->kH = 2;
    tilingData->kW = 2;
    tilingData->sD = 1;
    tilingData->sH = 1;
    tilingData->sW = 1;
    tilingData->padFront = 0;
    tilingData->padTop = 0;
    tilingData->padLeft = 0;
    tilingData->dilationD = 1;
    tilingData->dilationH = 1;
    tilingData->dilationW = 1;
    tilingData->dataFormat = 0;

    auto kernel = [](GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr) {
        ::max_pool3_d<MAX_POOL3_D_TPL_SCH_MODE_GENERAL>(xAddr, yAddr, workspaceAddr, tilingAddr);
    };

    ICPU_SET_TILING_KEY(MAX_POOL3_D_TILING_KEY_GENERAL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, workspace, tiling);

    AscendC::GmFree(reinterpret_cast<void*>(x));
    AscendC::GmFree(reinterpret_cast<void*>(y));
    AscendC::GmFree(reinterpret_cast<void*>(workspace));
    AscendC::GmFree(reinterpret_cast<void*>(tiling));
}

TEST_F(MaxPool3DKernelTest, Ndc1hwc0OutputWritesPackedValuesAndZeroPadding)
{
    constexpr size_t inputCount = 12;
    constexpr size_t outputCount = 64;
    const float input[inputCount] = {
        1.0F, 2.0F, 5.0F, 6.0F,
        -1.0F, -2.0F, 3.0F, 4.0F,
        8.0F, 9.0F, 7.0F, 10.0F,
    };

    auto* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(inputCount * sizeof(float)));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputCount * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(MaxPool3DTilingData)));

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    auto* xData = reinterpret_cast<float*>(x);
    auto* yData = reinterpret_cast<float*>(y);
    for (size_t i = 0; i < inputCount; ++i) {
        xData[i] = input[i];
    }
    for (size_t i = 0; i < outputCount; ++i) {
        yData[i] = -999.0F;
    }

    auto* tilingData = reinterpret_cast<MaxPool3DTilingData*>(tiling);
    tilingData->totalOut = outputCount;
    tilingData->normalCoreOut = outputCount;
    tilingData->n = 1;
    tilingData->inD = 2;
    tilingData->inH = 1;
    tilingData->inW = 2;
    tilingData->c = 3;
    tilingData->outD = 1;
    tilingData->outH = 1;
    tilingData->outW = 2;
    tilingData->kD = 2;
    tilingData->kH = 1;
    tilingData->kW = 1;
    tilingData->sD = 1;
    tilingData->sH = 1;
    tilingData->sW = 1;
    tilingData->padFront = 0;
    tilingData->padTop = 0;
    tilingData->padLeft = 0;
    tilingData->dilationD = 1;
    tilingData->dilationH = 1;
    tilingData->dilationW = 1;
    tilingData->dataFormat = 1;
    tilingData->outputLayout = 1;
    tilingData->outputC1 = 1;
    tilingData->outputC0 = 32;
    tilingData->outputC0Block = 16;

    auto kernel = [](GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr) {
        ::max_pool3_d<MAX_POOL3_D_TPL_SCH_MODE_GENERAL>(xAddr, yAddr, workspaceAddr, tilingAddr);
    };

    ICPU_SET_TILING_KEY(MAX_POOL3_D_TILING_KEY_GENERAL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, workspace, tiling);

    EXPECT_FLOAT_EQ(yData[0], 5.0F);
    EXPECT_FLOAT_EQ(yData[1], 6.0F);
    EXPECT_FLOAT_EQ(yData[2], 3.0F);
    EXPECT_FLOAT_EQ(yData[3], 4.0F);
    EXPECT_FLOAT_EQ(yData[4], 8.0F);
    EXPECT_FLOAT_EQ(yData[5], 10.0F);
    for (size_t i = 0; i < outputCount; ++i) {
        if (i < 6) {
            continue;
        }
        EXPECT_FLOAT_EQ(yData[i], 0.0F);
    }

    AscendC::GmFree(reinterpret_cast<void*>(x));
    AscendC::GmFree(reinterpret_cast<void*>(y));
    AscendC::GmFree(reinterpret_cast<void*>(workspace));
    AscendC::GmFree(reinterpret_cast<void*>(tiling));
}

} // namespace
