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
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#ifndef DTYPE_X
#define DTYPE_X float
#endif

#ifndef DTYPE_Y
#define DTYPE_Y DTYPE_X
#endif

#include "../../../op_kernel/elu_grad_v2.cpp"
#include "../../../op_kernel/elu_grad_v2_tiling_data.h"
#include "../../../op_kernel/elu_grad_v2_tiling_key.h"

using namespace std;

namespace {
float EluGradReference(float grad, float x, float alpha, float scale, float inputScale, bool isResult)
{
    if (x > 0.0F) {
        return grad * scale;
    }
    if (isResult) {
        return grad * inputScale * (x + alpha * scale);
    }
    return grad * alpha * scale * inputScale * std::exp(x * inputScale);
}

template <uint32_t schMode>
void RunKernelCase(const vector<float>& gradsData, const vector<float>& actsData, float alpha, float scale,
                   float inputScale, bool isResult)
{
    ASSERT_EQ(gradsData.size(), actsData.size());
    const size_t numel = gradsData.size();
    const size_t bytes = numel * sizeof(float);

    auto* grads = reinterpret_cast<float*>(AscendC::GmAlloc(bytes));
    auto* acts = reinterpret_cast<float*>(AscendC::GmAlloc(bytes));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(bytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024 * 1024));
    auto* tiling = reinterpret_cast<EluGradV2TilingData*>(AscendC::GmAlloc(sizeof(EluGradV2TilingData)));

    ASSERT_NE(grads, nullptr);
    ASSERT_NE(acts, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    for (size_t i = 0; i < numel; ++i) {
        grads[i] = gradsData[i];
        acts[i] = actsData[i];
        y[i] = 0.0F;
    }

    tiling->totalLength = static_cast<uint32_t>(numel);
    tiling->tileDataNum = static_cast<uint32_t>(numel);
    tiling->coreNum = 1U;
    tiling->bigCoreNum = 1U;
    tiling->bigCoreDataNum = static_cast<uint32_t>(numel);
    tiling->smallCoreDataNum = static_cast<uint32_t>(numel);
    tiling->lastCoreDataNum = static_cast<uint32_t>(numel);
    tiling->bufferOpen = 0U;
    tiling->computeChunk = static_cast<uint32_t>(numel);
    tiling->alpha = alpha;
    tiling->scale = scale;
    tiling->inputScale = inputScale;
    tiling->isResult = static_cast<uint8_t>(isResult);

    auto kernel = [](GM_ADDR gradsAddr, GM_ADDR actsAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr) {
        ::elu_grad_v2<schMode>(gradsAddr, actsAddr, yAddr, workspaceAddr, tilingAddr);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1U, reinterpret_cast<uint8_t*>(grads), reinterpret_cast<uint8_t*>(acts),
                reinterpret_cast<uint8_t*>(y), workspace, reinterpret_cast<uint8_t*>(tiling));

    for (size_t i = 0; i < numel; ++i) {
        const float expected = EluGradReference(gradsData[i], actsData[i], alpha, scale, inputScale, isResult);
        EXPECT_NEAR(y[i], expected, 1e-4F) << "index=" << i;
    }

    AscendC::GmFree(grads);
    AscendC::GmFree(acts);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
}  // namespace

class elu_grad_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "elu_grad_v2_test SetUp\n" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "elu_grad_v2_test TearDown\n" << endl;
    }
};

TEST_F(elu_grad_v2_test, test_safe_exp_case)
{
    RunKernelCase<ELU_GRAD_V2_TPL_SCH_MODE_SAFE_EXP>(
        {1.0F, -2.0F, 0.5F, 1.5F}, {-1.5F, -0.5F, 0.25F, 1.0F}, 1.2F, 0.7F, 1.1F, false);
}

TEST_F(elu_grad_v2_test, test_safe_result_case)
{
    RunKernelCase<ELU_GRAD_V2_TPL_SCH_MODE_SAFE_RESULT>(
        {1.0F, -2.0F, 0.5F, 1.5F}, {-0.8F, -0.2F, 0.25F, 1.0F}, 1.3F, 0.9F, 1.1F, true);
}
