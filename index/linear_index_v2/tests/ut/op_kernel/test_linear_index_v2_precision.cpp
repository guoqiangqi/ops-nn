/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "linear_index_v2_tiling_def.h"

extern "C" __global__ __aicore__ void linear_index_v2(
    GM_ADDR indexList, GM_ADDR stride, GM_ADDR valueSize, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

namespace {
template <typename T>
void CheckLinearIndexV2(const std::vector<int32_t>& sizes, const std::vector<int32_t>& strides)
{
    constexpr uint64_t count = 35;
    ASSERT_FALSE(sizes.empty());
    ASSERT_EQ(sizes.size(), strides.size());
    std::vector<std::vector<T>> inputs(sizes.size(), std::vector<T>(count));
    std::vector<int64_t> expected(count, 0);
    int64_t maxLinearIndex = 0;
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
        int64_t size = sizes[dim];
        ASSERT_GT(size, 0);
        ASSERT_GE(strides[dim], 0);
        maxLinearIndex += (size - 1) * strides[dim];
        ASSERT_LE(maxLinearIndex, std::numeric_limits<int32_t>::max());
        std::vector<int64_t> values = {-size, -size + 1, -1, 0, size - 2, size - 1};
        if (size > 1) {
            values.push_back(1);
        }
        for (uint64_t i = 0; i < count; ++i) {
            // Exercise all dimensions at their maximum together, then at their
            // negative boundary; other elements mix positive and negative indices.
            int64_t index = i == 0 ? size - 1 : (i == 1 ? -size : values[(i + dim) % values.size()]);
            ASSERT_GE(index, -size);
            ASSERT_LT(index, size);
            inputs[dim][i] = static_cast<T>(index);
            expected[i] += (index % size + size) % size * strides[dim];
        }
    }
    for (int64_t index : expected) {
        ASSERT_GE(index, 0);
        ASSERT_LE(index, std::numeric_limits<int32_t>::max());
    }
    // Tensor-list address table follows its byte offset in the first word.
    auto list = static_cast<uint64_t*>(AscendC::GmAlloc((sizes.size() + 1) * sizeof(uint64_t)));
    list[0] = sizeof(uint64_t);
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
        auto indices = static_cast<T*>(AscendC::GmAlloc(count * sizeof(T)));
        list[dim + 1] = reinterpret_cast<uint64_t>(indices);
        std::memcpy(indices, inputs[dim].data(), count * sizeof(T));
    }
    auto stride = static_cast<uint8_t*>(AscendC::GmAlloc(strides.size() * sizeof(int32_t)));
    auto size = static_cast<uint8_t*>(AscendC::GmAlloc(sizes.size() * sizeof(int32_t)));
    auto output = static_cast<int32_t*>(AscendC::GmAlloc(count * sizeof(int32_t)));
    auto workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LinearIndexV2TilingData)));
    std::memcpy(stride, strides.data(), strides.size() * sizeof(int32_t));
    std::memcpy(size, sizes.data(), sizes.size() * sizeof(int32_t));
    std::memset(workspace, 0, 16 * 1024 * 1024);
    LinearIndexV2TilingData data{};
    data.params.usedCoreNum = 1;
    data.params.tensorId = sizes.size();
    data.params.formerCoreNum = 1;
    data.params.formerCoreDataNum = count;
    data.params.formerCoreFormerDataNum = 16;
    data.params.formerCoreTailDataNum = 3;
    data.params.formerCoreFormerTime = 2;
    data.params.formerCoreTailTime = 1;
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(sizeof(T) == sizeof(int64_t) ? 0 : 1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(linear_index_v2, 1, reinterpret_cast<GM_ADDR>(list), stride, size,
                reinterpret_cast<GM_ADDR>(output), workspace, tiling);
    for (uint64_t i = 0; i < count; ++i) {
        EXPECT_EQ(output[i], expected[i]) << "position=" << i << ", size=" << sizes[0];
        if (output[i] != expected[i]) {
            break;
        }
    }
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
        AscendC::GmFree(reinterpret_cast<void*>(list[dim + 1]));
    }
    AscendC::GmFree(list);
    AscendC::GmFree(stride);
    AscendC::GmFree(size);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

TEST(LinearIndexV2Precision, ValidIndexBoundaries)
{
    // 13103685 and 16000008 reproduce reciprocal-multiplication rounding even
    // though size and size - 1 are both exactly representable in float32.
    for (int32_t size : {1, 2, 3, 41, 43, 13103685, 16000008, 16777216, 16777217, 2147483647}) {
        CheckLinearIndexV2<int32_t>({size}, {1});
        CheckLinearIndexV2<int64_t>({size}, {1});
    }
}

TEST(LinearIndexV2Precision, MultipleIndicesAndStrides)
{
    CheckLinearIndexV2<int32_t>({41, 43}, {43, 1});
    CheckLinearIndexV2<int64_t>({41, 43}, {43, 1});
    CheckLinearIndexV2<int32_t>({3, 41, 43}, {1763, 43, 1});
    CheckLinearIndexV2<int64_t>({3, 41, 43}, {1763, 43, 1});
    CheckLinearIndexV2<int32_t>({2, 3, 5, 7, 2, 3, 5, 7}, {22050, 7350, 1470, 210, 105, 35, 7, 1});
    CheckLinearIndexV2<int64_t>({2, 3, 5, 7, 2, 3, 5, 7}, {22050, 7350, 1470, 210, 105, 35, 7, 1});
}

TEST(LinearIndexV2Precision, LinearIndexNearInt32Limit)
{
    // The maximum combined index is 2147418111, still within INT32 range.
    CheckLinearIndexV2<int32_t>({2, 32768, 32767}, {1073709056, 32767, 1});
    CheckLinearIndexV2<int64_t>({2, 32768, 32767}, {1073709056, 32767, 1});
}
