/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "gtest/gtest.h"
#include "scatter_add_tiling_data.h"
#include "tikicpulib.h"
#include "../../../op_kernel/scatter_add.cpp"

class scatter_add_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "scatter_add_kernel_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "scatter_add_kernel_test TearDown" << std::endl; }
};

TEST_F(scatter_add_kernel_test, fp32_int32_small_atomic_batch)
{
    constexpr uint64_t varRows = 4;
    constexpr uint64_t sliceSize = 2;
    constexpr uint64_t indicesNum = 4;
    constexpr uint64_t varNum = varRows * sliceSize;
    constexpr uint64_t varBytes = varNum * sizeof(float);
    constexpr uint64_t indicesBytes = indicesNum * sizeof(int32_t);
    constexpr uint64_t updatesBytes = indicesNum * sliceSize * sizeof(float);
    constexpr uint64_t tilingBytes = sizeof(ScatterAddTilingData);

    auto* var = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varBytes));
    auto* indices = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(indicesBytes));
    auto* updates = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(updatesBytes));
    auto* out = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varBytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));

    auto* varData = reinterpret_cast<float*>(var);
    auto* updatesData = reinterpret_cast<float*>(updates);
    auto* indicesData = reinterpret_cast<int32_t*>(indices);
    const std::array<float, varNum> varInit = {1.0F, 1.0F, 2.0F, 2.0F, 3.0F, 3.0F, 4.0F, 4.0F};
    const std::array<int32_t, indicesNum> indicesInit = {1, 1, 3, 0};
    const std::array<float, indicesNum * sliceSize> updatesInit = {0.5F, 1.5F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};
    for (uint64_t i = 0; i < varNum; ++i) {
        varData[i] = varInit[i];
    }
    for (uint64_t i = 0; i < indicesNum; ++i) {
        indicesData[i] = indicesInit[i];
    }
    for (uint64_t i = 0; i < indicesNum * sliceSize; ++i) {
        updatesData[i] = updatesInit[i];
    }

    auto* tilingData = reinterpret_cast<ScatterAddTilingData*>(tiling);
    tilingData->varRows = varRows;
    tilingData->sliceSize = sliceSize;
    tilingData->indicesNum = indicesNum;
    tilingData->varNum = varNum;
    tilingData->tileElems = 8;
    tilingData->cacheElems = 8;
    tilingData->usedCoreNum = 1;
    tilingData->mode = 1;
    tilingData->bufferNum = 1;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_add<0>, 1, var, indices, updates, out, workspace, tiling);

    const std::array<float, varNum> expected = {7.0F, 8.0F, 4.5F, 6.5F, 3.0F, 3.0F, 8.0F, 9.0F};
    for (uint64_t i = 0; i < varNum; ++i) {
        EXPECT_NEAR(varData[i], expected[i], 1e-5F);
    }

    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
