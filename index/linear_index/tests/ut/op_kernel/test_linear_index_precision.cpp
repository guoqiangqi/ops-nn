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

extern "C" __global__ __aicore__ void linear_index(
    GM_ADDR indices, GM_ADDR var, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

namespace {
template <typename T>
void CheckLinearIndex(int mode, uint64_t stride, uint64_t count, uint64_t cores, uint64_t tileSize)
{
    LinearIndexTilingDataDef data{};
    data.usedCoreNum = cores;
    data.eachCount = (count + cores - 1) / cores;
    data.lastCount = count - data.eachCount * (cores - 1);
    data.indicesCount = count;
    data.eachNum = std::min(data.eachCount, tileSize);
    data.eachLoop = (data.eachCount + data.eachNum - 1) / data.eachNum;
    data.eachTail = data.eachCount - (data.eachLoop - 1) * data.eachNum;
    data.lastNum = std::min(data.lastCount, tileSize);
    data.lastLoop = (data.lastCount + data.lastNum - 1) / data.lastNum;
    data.lastTail = data.lastCount - (data.lastLoop - 1) * data.lastNum;
    data.indicesAlign = (data.eachNum + 7) / 8 * 8;
    data.target = 17;
    data.selfStride = stride + 3;
    data.indicesStride = stride;

    auto indices = static_cast<T*>(AscendC::GmAlloc(count * sizeof(T)));
    auto output = static_cast<int32_t*>(AscendC::GmAlloc(count * sizeof(int32_t)));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(data)));
    for (uint64_t i = 0; i < count; ++i) {
        indices[i] = static_cast<T>(static_cast<int64_t>(i % 34) - 17);
        output[i] = -1;
    }
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(mode * 10 + (sizeof(T) == sizeof(int64_t) ? 2 : 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(linear_index, cores, reinterpret_cast<GM_ADDR>(indices), nullptr,
                reinterpret_cast<GM_ADDR>(output), nullptr, tiling);

    for (uint64_t i = 0; i < count; ++i) {
        int32_t index = static_cast<int32_t>(indices[i]);
        index = index < 0 ? index + data.target : index;
        int32_t expected = index;
        if (mode == 1) {
            expected = index * data.selfStride + i % stride;
        } else if (mode == 2) {
            expected = index + (i / stride) * data.selfStride;
        }
        EXPECT_EQ(output[i], expected) << "position=" << i << ", stride=" << stride << ", mode=" << mode;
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
    for (uint64_t stride : {1, 2, 3, 7, 32, 41, 43, 97}) {
        for (int mode : {0, 1, 2}) {
            CheckLinearIndex<int32_t>(mode, stride, 3 * stride + 7, 1, 512);
            CheckLinearIndex<int64_t>(mode, stride, 3 * stride + 7, 1, 512);
        }
    }
}

TEST(LinearIndexPrecision, MultipleCoresLoopsAndTail)
{
    // Exercise exact divisor steps, steps smaller/larger than the divisor,
    // repeated remainder wraps, and a partial final tile on multiple cores.
    for (uint64_t stride : {1, 3, 32, 41, 97, 257}) {
        for (int mode : {1, 2}) {
            CheckLinearIndex<int32_t>(mode, stride, 1031, 3, 64);
            CheckLinearIndex<int64_t>(mode, stride, 1031, 3, 64);
        }
    }
    for (int mode : {1, 2}) {
        CheckLinearIndex<int32_t>(mode, 41, 1031, 3, 82);
        CheckLinearIndex<int64_t>(mode, 41, 1031, 3, 82);
        // The final core has one shorter tile while the other cores need two.
        CheckLinearIndex<int32_t>(mode, 41, 193, 3, 64);
        CheckLinearIndex<int64_t>(mode, 41, 193, 3, 64);
    }
}
