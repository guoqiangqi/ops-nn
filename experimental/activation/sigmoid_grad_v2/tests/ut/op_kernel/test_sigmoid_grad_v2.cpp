/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file test_sigmoid_grad_v2.cpp
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/sigmoid_grad_v2.cpp"

namespace {
template <typename T>
void FillOneCoreTiling(SigmoidGradV2TilingData* tiling, uint64_t totalNum, uint64_t tileDataNum)
{
    const uint64_t elementsPerBlock = 32 / sizeof(T);
    const uint64_t scheduledNum = (totalNum + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
    const uint64_t tileNum = (scheduledNum + tileDataNum - 1) / tileDataNum;
    const uint64_t tailNum = scheduledNum - (tileNum - 1) * tileDataNum;
    tiling->smallCoreDataNum = scheduledNum;
    tiling->bigCoreDataNum = scheduledNum;
    tiling->finalBigTileNum = tileNum;
    tiling->finalSmallTileNum = tileNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = tailNum;
    tiling->bigTailDataNum = tailNum;
    tiling->tailBlockNum = 0;
    tiling->totalDataNum = totalNum;
}

template <typename T, uint32_t TilingKey>
void RunZeroSmokeCase()
{
    constexpr uint64_t totalNum = 133;
    constexpr uint64_t tileDataNum = 128;
    const size_t bytes = totalNum * sizeof(T);
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* dy = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* dx = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SigmoidGradV2TilingData)));
    ASSERT_NE(y, nullptr);
    ASSERT_NE(dy, nullptr);
    ASSERT_NE(dx, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memset(y, 0, bytes);
    std::memset(dy, 0, bytes);
    std::memset(dx, 0xA5, bytes);
    FillOneCoreTiling<T>(reinterpret_cast<SigmoidGradV2TilingData*>(tiling), totalNum, tileDataNum);

    ICPU_SET_TILING_KEY(TilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernel = [](GM_ADDR yAddr, GM_ADDR dyAddr, GM_ADDR dxAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr) {
        ::sigmoid_grad_v2<TilingKey>(yAddr, dyAddr, dxAddr, wsAddr, tilingAddr);
    };
    ICPU_RUN_KF(kernel, 1, y, dy, dx, workspace, tiling);

    for (size_t i = 0; i < bytes; ++i) {
        EXPECT_EQ(dx[i], 0U);
    }
    AscendC::GmFree(y);
    AscendC::GmFree(dy);
    AscendC::GmFree(dx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
}  // namespace

TEST(SigmoidGradV2KernelTest, float32_unaligned_accuracy)
{
    constexpr uint64_t totalNum = 133;
    constexpr uint64_t tileDataNum = 128;
    const size_t bytes = totalNum * sizeof(float);
    auto* yRaw = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto* dyRaw = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto* dxRaw = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tilingRaw = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SigmoidGradV2TilingData)));
    ASSERT_NE(yRaw, nullptr);
    ASSERT_NE(dyRaw, nullptr);
    ASSERT_NE(dxRaw, nullptr);
    ASSERT_NE(tilingRaw, nullptr);
    auto* y = reinterpret_cast<float*>(yRaw);
    auto* dy = reinterpret_cast<float*>(dyRaw);
    auto* dx = reinterpret_cast<float*>(dxRaw);
    auto* tiling = reinterpret_cast<SigmoidGradV2TilingData*>(tilingRaw);
    for (uint64_t i = 0; i < totalNum; ++i) {
        y[i] = 0.25F;
        dy[i] = 2.0F;
        dx[i] = -1.0F;
    }
    FillOneCoreTiling<float>(tiling, totalNum, tileDataNum);

    ICPU_SET_TILING_KEY(SIGMOID_GRAD_V2_TPL_FLOAT);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernel = [](GM_ADDR yAddr, GM_ADDR dyAddr, GM_ADDR dxAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr) {
        ::sigmoid_grad_v2<SIGMOID_GRAD_V2_TPL_FLOAT>(yAddr, dyAddr, dxAddr, wsAddr, tilingAddr);
    };
    ICPU_RUN_KF(kernel, 1, yRaw, dyRaw, dxRaw, workspace, tilingRaw);

    for (uint64_t i = 0; i < totalNum; ++i) {
        EXPECT_NEAR(dx[i], 0.375F, 1e-6F);
    }
    AscendC::GmFree(yRaw);
    AscendC::GmFree(dyRaw);
    AscendC::GmFree(dxRaw);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingRaw);
}

TEST(SigmoidGradV2KernelTest, float16_unaligned_smoke)
{
    RunZeroSmokeCase<half, SIGMOID_GRAD_V2_TPL_FLOAT16>();
}

TEST(SigmoidGradV2KernelTest, bfloat16_unaligned_smoke)
{
    RunZeroSmokeCase<bfloat16_t, SIGMOID_GRAD_V2_TPL_BF16>();
}
