/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_linear_index_tiling_def.h"

extern "C" __global__ __aicore__ void linear_index(GM_ADDR indices, GM_ADDR var, GM_ADDR output, GM_ADDR workspace,
                                                   GM_ADDR tiling);

namespace {
constexpr uint64_t DMA_BLOCK_BYTES = 32;
constexpr uint64_t INT32_ELEMENTS_PER_BLOCK = DMA_BLOCK_BYTES / sizeof(int32_t);
constexpr int NORMALIZE_ONLY_MODE = 0;
constexpr int COMBINE_DIM0_MODE = 1;
constexpr int COMBINE_DIM1_MODE = 2;
constexpr int TILING_MODE_FACTOR = 10;
constexpr int INT32_DTYPE_KEY = 1;
constexpr int INT64_DTYPE_KEY = 2;
constexpr int32_t INDEXED_DIMENSION_SIZE = 17;
constexpr uint64_t SELF_STRIDE_PADDING = 3;

template <typename T>
void CheckLinearIndex(int mode, uint64_t indicesStride, uint64_t count, uint64_t coreCount, uint64_t tileSize)
{
    LinearIndexTilingDataDef data{};
    data.usedCoreNum = coreCount;
    data.eachCount = (count + coreCount - 1) / coreCount;
    data.lastCount = count - data.eachCount * (coreCount - 1);
    data.indicesCount = count;
    data.eachNum = std::min(data.eachCount, tileSize);
    data.eachLoop = (data.eachCount + data.eachNum - 1) / data.eachNum;
    data.eachTail = data.eachCount - (data.eachLoop - 1) * data.eachNum;
    data.lastNum = std::min(data.lastCount, tileSize);
    data.lastLoop = (data.lastCount + data.lastNum - 1) / data.lastNum;
    data.lastTail = data.lastCount - (data.lastLoop - 1) * data.lastNum;
    data.indicesAlign = (data.eachNum + INT32_ELEMENTS_PER_BLOCK - 1) / INT32_ELEMENTS_PER_BLOCK *
                        INT32_ELEMENTS_PER_BLOCK;
    data.target = INDEXED_DIMENSION_SIZE;
    data.selfStride = indicesStride + SELF_STRIDE_PADDING;
    data.indicesStride = indicesStride;

    auto indices = static_cast<T*>(AscendC::GmAlloc(count * sizeof(T)));
    auto output = static_cast<int32_t*>(AscendC::GmAlloc(count * sizeof(int32_t)));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(data)));
    for (uint64_t i = 0; i < count; ++i) {
        indices[i] = static_cast<T>(static_cast<int64_t>(i % (2 * INDEXED_DIMENSION_SIZE)) - INDEXED_DIMENSION_SIZE);
        output[i] = -1;
    }
    std::memcpy(tiling, &data, sizeof(data));
    constexpr int dtypeKey = sizeof(T) == sizeof(int64_t) ? INT64_DTYPE_KEY : INT32_DTYPE_KEY;
    ICPU_SET_TILING_KEY(mode * TILING_MODE_FACTOR + dtypeKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(linear_index, coreCount, reinterpret_cast<GM_ADDR>(indices), nullptr, reinterpret_cast<GM_ADDR>(output),
                nullptr, tiling);

    for (uint64_t i = 0; i < count; ++i) {
        int32_t index = static_cast<int32_t>(indices[i]);
        index = index < 0 ? index + data.target : index;
        int32_t expected = index;
        if (mode == COMBINE_DIM0_MODE) {
            expected = index * data.selfStride + i % indicesStride;
        } else if (mode == COMBINE_DIM1_MODE) {
            expected = index + (i / indicesStride) * data.selfStride;
        }
        EXPECT_EQ(output[i], expected) << "position=" << i << ", stride=" << indicesStride << ", mode=" << mode;
        if (output[i] != expected) {
            break;
        }
    }
    AscendC::GmFree(indices);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
}
} // namespace

TEST(LinearIndexPrecision, ReciprocalBoundaries)
{
    constexpr uint64_t divisorSteps = 3;
    constexpr uint64_t singleTileCapacity = 512;
    for (uint64_t stride : {1, 2, 3, 7, 32, 41, 43, 97}) {
        const uint64_t count = divisorSteps * stride + INT32_ELEMENTS_PER_BLOCK - 1;
        for (int mode : {NORMALIZE_ONLY_MODE, COMBINE_DIM0_MODE, COMBINE_DIM1_MODE}) {
            CheckLinearIndex<int32_t>(mode, stride, count, 1, singleTileCapacity);
            CheckLinearIndex<int64_t>(mode, stride, count, 1, singleTileCapacity);
        }
    }
}

TEST(LinearIndexPrecision, MultipleCoresLoopsAndTail)
{
    constexpr uint64_t coreCount = 3;
    constexpr uint64_t tileElements = 64;
    constexpr uint64_t multiLoopElements = 1031;
    constexpr uint64_t reciprocalBoundaryStride = 41;
    constexpr uint64_t exactDivisorTileElements = 2 * reciprocalBoundaryStride;
    constexpr uint64_t unequalCoreElements = coreCount * tileElements + 1;
    // Exercise exact divisor steps, steps smaller/larger than the divisor,
    // repeated remainder wraps, and a partial final tile on multiple cores.
    for (uint64_t stride : {1, 3, 32, 41, 97, 257}) {
        for (int mode : {COMBINE_DIM0_MODE, COMBINE_DIM1_MODE}) {
            CheckLinearIndex<int32_t>(mode, stride, multiLoopElements, coreCount, tileElements);
            CheckLinearIndex<int64_t>(mode, stride, multiLoopElements, coreCount, tileElements);
        }
    }
    for (int mode : {COMBINE_DIM0_MODE, COMBINE_DIM1_MODE}) {
        CheckLinearIndex<int32_t>(mode, reciprocalBoundaryStride, multiLoopElements, coreCount,
                                  exactDivisorTileElements);
        CheckLinearIndex<int64_t>(mode, reciprocalBoundaryStride, multiLoopElements, coreCount,
                                  exactDivisorTileElements);
        // The final core has one shorter tile while the other cores need two.
        CheckLinearIndex<int32_t>(mode, reciprocalBoundaryStride, unequalCoreElements, coreCount, tileElements);
        CheckLinearIndex<int64_t>(mode, reciprocalBoundaryStride, unequalCoreElements, coreCount, tileElements);
    }
}
