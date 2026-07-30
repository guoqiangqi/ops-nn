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
#include <cstring>
#include <vector>
#include "group_norm_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

extern "C" __global__ __aicore__ void group_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                  GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling);

namespace {
int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

void ExecuteCase(const std::vector<int64_t>& xShape, const std::vector<int64_t>& affineShape,
                 const std::vector<int64_t>& statsShape, uint32_t blockDim, const GroupNormTilingData& hostTiling)
{
    constexpr size_t workspaceSize = 16U * 1024U * 1024U;
    const size_t xBytes = ShapeSize(xShape) * sizeof(float);
    const size_t affineBytes = ShapeSize(affineShape) * sizeof(float);
    const size_t statsBytes = ShapeSize(statsShape) * sizeof(float);

    auto x = static_cast<uint8_t*>(AscendC::GmAlloc((xBytes + 31U) / 32U * 32U));
    auto gamma = static_cast<uint8_t*>(AscendC::GmAlloc((affineBytes + 31U) / 32U * 32U));
    auto beta = static_cast<uint8_t*>(AscendC::GmAlloc((affineBytes + 31U) / 32U * 32U));
    auto y = static_cast<uint8_t*>(AscendC::GmAlloc((xBytes + 31U) / 32U * 32U));
    auto mean = static_cast<uint8_t*>(AscendC::GmAlloc((statsBytes + 31U) / 32U * 32U));
    auto rstd = static_cast<uint8_t*>(AscendC::GmAlloc((statsBytes + 31U) / 32U * 32U));
    auto workspace = static_cast<uint8_t*>(AscendC::GmAlloc(workspaceSize));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(GroupNormTilingData)));
    std::memcpy(tiling, &hostTiling, sizeof(hostTiling));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(group_norm, (blockDim + 1U) / 2U, x, gamma, beta, y, mean, rstd, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(y);
    AscendC::GmFree(mean);
    AscendC::GmFree(rstd);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

class GroupNormKernelTest : public testing::Test {};

TEST_F(GroupNormKernelTest, WelfordPerfFloat32)
{
    GroupNormTilingData tiling{};
    tiling.numGroups = 1;
    tiling.hwNum = 1024;
    tiling.elemNum = 16384;
    tiling.shapeC = 16;
    tiling.shapeD = 16;
    tiling.realCoreNum = 2;
    tiling.numPerCore = 1;
    tiling.numLastCore = 1;
    tiling.processSize = 15360;
    tiling.loopNum = 2;
    tiling.loopTail = 1024;
    tiling.innerLoopNum = 1;
    tiling.innerLoopTail = 0;
    tiling.tilingKey = 1100;
    tiling.epsilon = 1e-5F;
    tiling.parallelN = 15824;
    tiling.ubSize = 253952;
    tiling.dichotomyAddPower = 8192;
    tiling.dichotomyAddK = 1;
    tiling.dichotomyAddLastNum = 64;
    ExecuteCase({2, 16, 32, 32}, {16}, {2, 1}, 2, tiling);
}

TEST_F(GroupNormKernelTest, TwoPassPerfFloat32)
{
    GroupNormTilingData tiling{};
    tiling.numGroups = 4;
    tiling.hwNum = 64;
    tiling.elemNum = 512;
    tiling.shapeC = 32;
    tiling.shapeD = 8;
    tiling.realCoreNum = 8;
    tiling.numPerCore = 1;
    tiling.numLastCore = 1;
    tiling.processSize = 15360;
    tiling.loopNum = 1;
    tiling.loopTail = 512;
    tiling.innerLoopNum = 1;
    tiling.innerLoopTail = 64;
    tiling.tilingKey = 1110;
    tiling.epsilon = 1e-5F;
    tiling.parallelN = 0;
    tiling.ubSize = 253952;
    tiling.dichotomyAddPower = 256;
    tiling.dichotomyAddK = 0;
    tiling.dichotomyAddLastNum = 4;
    ExecuteCase({2, 32, 8, 8}, {32}, {2, 4}, 8, tiling);
}

