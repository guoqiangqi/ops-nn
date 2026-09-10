/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_linear_index_v2.cpp
 * \brief
 */
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "linear_index_v2_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "tensor_list_operate.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void linear_index_v2(GM_ADDR indexList, GM_ADDR stride, GM_ADDR valueSize,
                                                      GM_ADDR output, GM_ADDR workSpace, GM_ADDR tiling);
class linear_index_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "linear_index_v2_test SetUp\n" << endl; }
    static void TearDownTestCase()
    {
        cout << "linear_index_v2_test TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./linear_index_v2_data");
    }
};

TEST_F(linear_index_v2_test, test_case_0)
{
    std::vector<std::vector<uint64_t>> idx_shape{{3}, {3}};
    size_t stride_size = 2 * sizeof(int);
    size_t value_size = 2 * sizeof(int);
    size_t output_size = 3 * sizeof(int);
    size_t tiling_size = sizeof(LinearIndexV2TilingData);

    kernel_ut::SetupTestEnvironment("index/linear_index_v2/tests/ut/op_kernel/linear_index_v2_data",
                                    "linear_index_v2_data");
    kernel_ut::RunGenData("./linear_index_v2_data", {});
    kernel_ut::RunGenTiling("./linear_index_v2_data", {"test_case_continuous"});

    uint8_t* idx_list = CreateTensorList<int32_t>(idx_shape);
    uint8_t* stride = (uint8_t*)AscendC::GmAlloc(stride_size);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(value_size);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_size);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(output_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);

    memset(workspace, 0, 16 * 1024 * 1024);
    uint32_t blockDim = 3;

    string path = kernel_ut::GetTestWorkDir();
    ReadFile(path + "/linear_index_v2_data/stride.bin", stride_size, stride, stride_size);
    ReadFile(path + "/linear_index_v2_data/value.bin", value_size, value, value_size);
    ReadFile(path + "/linear_index_v2_data/tiling.bin", tiling_size, tiling, tiling_size);

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(linear_index_v2, blockDim, idx_list, stride, value, output, workspace, tiling);

    FreeTensorList<int32_t>(idx_list, idx_shape);
    AscendC::GmFree(stride);
    AscendC::GmFree(value);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

namespace {
constexpr uint64_t FULL_TILE_ELEMENTS = 16;
constexpr uint64_t FULL_TILE_COUNT = 2;
constexpr uint64_t TAIL_TILE_ELEMENTS = 3;
constexpr uint64_t TAIL_TILE_COUNT = 1;
constexpr uint64_t TILE_COUNT = FULL_TILE_COUNT + TAIL_TILE_COUNT;
constexpr uint64_t PRECISION_COUNT = FULL_TILE_COUNT * FULL_TILE_ELEMENTS + TAIL_TILE_COUNT * TAIL_TILE_ELEMENTS;
constexpr uint64_t TEST_CORE_COUNT = 1;
constexpr uint64_t TENSOR_LIST_HEADER_WORDS = 1;
constexpr uint64_t KERNEL_WORKSPACE_BYTES = 16 * 1024 * 1024;
constexpr uint64_t INT64_TILING_KEY = 0;
constexpr uint64_t INT32_TILING_KEY = 1;
constexpr int32_t INT32_MIN_VALUE = std::numeric_limits<int32_t>::min();
constexpr int32_t INT32_MAX_VALUE = std::numeric_limits<int32_t>::max();
constexpr int32_t FP32_EXACT_INTEGER_LIMIT = int32_t{1} << std::numeric_limits<float>::digits;
constexpr int32_t FP32_EXACT_HALF_INTEGER_LIMIT = FP32_EXACT_INTEGER_LIMIT / 2;
constexpr int32_t FP32_SPACING_NEAR_INT32_MAX = int32_t{1} << (std::numeric_limits<int32_t>::digits -
                                                               std::numeric_limits<float>::digits);
constexpr int64_t INT32_POSITIVE_BOUNDARY = static_cast<int64_t>(INT32_MAX_VALUE) + 1;
constexpr int64_t UINT32_VALUE_RANGE = int64_t{1} << std::numeric_limits<uint32_t>::digits;
constexpr int64_t WIDE_INDEX_MAGNITUDE = int64_t{1} << 40;

template <typename T>
void RunLinearIndexV2(const std::vector<std::vector<T>>& inputs, const std::vector<int32_t>& sizes,
                      const std::vector<int32_t>& strides, const std::vector<int64_t>& expected)
{
    constexpr uint64_t count = PRECISION_COUNT;
    ASSERT_FALSE(sizes.empty());
    ASSERT_EQ(sizes.size(), strides.size());
    ASSERT_EQ(sizes.size(), inputs.size());
    ASSERT_EQ(expected.size(), count);
    for (const auto& input : inputs) {
        ASSERT_EQ(input.size(), count);
    }
    // Tensor-list address table follows its byte offset in the first word.
    auto list = static_cast<uint64_t*>(AscendC::GmAlloc((sizes.size() + TENSOR_LIST_HEADER_WORDS) * sizeof(uint64_t)));
    list[0] = TENSOR_LIST_HEADER_WORDS * sizeof(uint64_t);
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
        auto indices = static_cast<T*>(AscendC::GmAlloc(count * sizeof(T)));
        list[dim + TENSOR_LIST_HEADER_WORDS] = reinterpret_cast<uint64_t>(indices);
        std::memcpy(indices, inputs[dim].data(), count * sizeof(T));
    }
    auto strideBuffer = static_cast<uint8_t*>(AscendC::GmAlloc(strides.size() * sizeof(int32_t)));
    auto valueSizeBuffer = static_cast<uint8_t*>(AscendC::GmAlloc(sizes.size() * sizeof(int32_t)));
    auto output = static_cast<int32_t*>(AscendC::GmAlloc(count * sizeof(int32_t)));
    auto workspace = static_cast<uint8_t*>(AscendC::GmAlloc(KERNEL_WORKSPACE_BYTES));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LinearIndexV2TilingData)));
    std::memcpy(strideBuffer, strides.data(), strides.size() * sizeof(int32_t));
    std::memcpy(valueSizeBuffer, sizes.data(), sizes.size() * sizeof(int32_t));
    std::memset(workspace, 0, KERNEL_WORKSPACE_BYTES);
    LinearIndexV2TilingData data{};
    data.params.usedCoreNum = TEST_CORE_COUNT;
    data.params.tensorId = sizes.size();
    data.params.formerCoreNum = TEST_CORE_COUNT;
    data.params.formerCoreDataNum = count;
    data.params.formerCoreFormerDataNum = FULL_TILE_ELEMENTS;
    data.params.formerCoreTailDataNum = TAIL_TILE_ELEMENTS;
    data.params.formerCoreFormerTime = FULL_TILE_COUNT;
    data.params.formerCoreTailTime = TAIL_TILE_COUNT;
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(sizeof(T) == sizeof(int64_t) ? INT64_TILING_KEY : INT32_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(linear_index_v2, TEST_CORE_COUNT, reinterpret_cast<GM_ADDR>(list), strideBuffer, valueSizeBuffer,
                reinterpret_cast<GM_ADDR>(output), workspace, tiling);
    for (uint64_t i = 0; i < count; ++i) {
        EXPECT_EQ(output[i], expected[i]) << "position=" << i << ", size=" << sizes[0];
        if (output[i] != expected[i]) {
            break;
        }
    }
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
        AscendC::GmFree(reinterpret_cast<void*>(list[dim + TENSOR_LIST_HEADER_WORDS]));
    }
    AscendC::GmFree(list);
    AscendC::GmFree(strideBuffer);
    AscendC::GmFree(valueSizeBuffer);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

template <typename T>
void CheckLinearIndexV2(const std::vector<int32_t>& sizes, const std::vector<int32_t>& strides)
{
    constexpr uint64_t count = PRECISION_COUNT;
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
        ASSERT_LE(maxLinearIndex, INT32_MAX_VALUE);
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
        ASSERT_LE(index, INT32_MAX_VALUE);
    }
    RunLinearIndexV2(inputs, sizes, strides, expected);
}

template <typename T>
void CheckExtendedModulo(const std::vector<int32_t>& sizes, const std::vector<int32_t>& strides)
{
    ASSERT_FALSE(sizes.empty());
    ASSERT_EQ(sizes.size(), strides.size());
    std::vector<int64_t> values = {std::numeric_limits<T>::min(),
                                   static_cast<int64_t>(std::numeric_limits<T>::min()) + 1,
                                   -129,
                                   -86,
                                   -44,
                                   -43,
                                   -42,
                                   -41,
                                   -1,
                                   0,
                                   1,
                                   40,
                                   41,
                                   42,
                                   43,
                                   44,
                                   86,
                                   129,
                                   static_cast<int64_t>(std::numeric_limits<T>::max()) - 1,
                                   std::numeric_limits<T>::max()};
    if constexpr (sizeof(T) == sizeof(int64_t)) {
        const std::vector<int64_t> wideValues = {-WIDE_INDEX_MAGNITUDE - 1,    -UINT32_VALUE_RANGE - 1,
                                                 -INT32_POSITIVE_BOUNDARY - 1, -INT32_POSITIVE_BOUNDARY,
                                                 INT32_POSITIVE_BOUNDARY - 1,  INT32_POSITIVE_BOUNDARY,
                                                 UINT32_VALUE_RANGE - 1,       UINT32_VALUE_RANGE,
                                                 UINT32_VALUE_RANGE + 1,       WIDE_INDEX_MAGNITUDE + 1};
        values.insert(values.end(), wideValues.begin(), wideValues.end());
    }
    ASSERT_LE(values.size(), PRECISION_COUNT);
    std::vector<std::vector<T>> inputs(sizes.size(), std::vector<T>(PRECISION_COUNT));
    std::vector<int64_t> expected(PRECISION_COUNT, 0);
    for (uint64_t i = 0; i < PRECISION_COUNT; ++i) {
        __int128 total = 0;
        for (size_t dim = 0; dim < sizes.size(); ++dim) {
            inputs[dim][i] = static_cast<T>(values[(i + dim) % values.size()]);
            __int128 index = inputs[dim][i];
            __int128 divisor = sizes[dim];
            __int128 remainder = index;
            if (divisor == 0) {
                // Preserve the original CAST_NONE saturation when INT64 is
                // narrowed to INT32 before multiplication by the stride.
                if (remainder < INT32_MIN_VALUE) {
                    remainder = INT32_MIN_VALUE;
                } else if (remainder > INT32_MAX_VALUE) {
                    remainder = INT32_MAX_VALUE;
                }
            } else {
                // Independent positive-modulus reference, then map to the
                // divisor's sign. Wide arithmetic also covers INT64_MIN / -1.
                __int128 magnitude = divisor < 0 ? -divisor : divisor;
                remainder = (index % magnitude + magnitude) % magnitude;
                if (divisor < 0 && remainder != 0) {
                    remainder -= magnitude;
                }
            }
            total += remainder * strides[dim];
        }
        // After remainder calculation or saturating narrowing for size == 0,
        // stride multiplication and atomic accumulation retain the low 32 bits.
        uint32_t bits = static_cast<uint32_t>(total);
        int32_t wrapped = 0;
        std::memcpy(&wrapped, &bits, sizeof(wrapped));
        expected[i] = wrapped;
    }
    RunLinearIndexV2(inputs, sizes, strides, expected);
}

template <typename T>
void CheckNormalizationGateTiles(int32_t size, const std::vector<std::vector<int64_t>>& tileValues)
{
    ASSERT_EQ(tileValues.size(), TILE_COUNT);
    ASSERT_GT(size, 0);
    SCOPED_TRACE(testing::Message() << "size=" << size << ", indexBits=" << sizeof(T) * CHAR_BIT);
    std::vector<std::vector<T>> inputs(1, std::vector<T>(PRECISION_COUNT));
    std::vector<int64_t> expected(PRECISION_COUNT);
    // Match RunLinearIndexV2's two 16-element blocks and three-element tail.
    // Keeping separate boundary bands in separate blocks allows the gate to
    // accept some blocks even when other blocks require exact remainder.
    constexpr uint64_t tileOffsets[] = {0, FULL_TILE_ELEMENTS, FULL_TILE_COUNT * FULL_TILE_ELEMENTS, PRECISION_COUNT};
    for (size_t tile = 0; tile < tileValues.size(); ++tile) {
        std::vector<int64_t> representable;
        for (int64_t value : tileValues[tile]) {
            if (value >= std::numeric_limits<T>::min() && value <= std::numeric_limits<T>::max()) {
                representable.push_back(value);
            }
        }
        // Neighbours beyond the INT32 endpoints can only be supplied by INT64.
        // If an entire band is unrepresentable, exercise exactly size instead.
        if (representable.empty()) {
            representable.push_back(size);
        }
        for (uint64_t i = tileOffsets[tile]; i < tileOffsets[tile + 1]; ++i) {
            inputs[0][i] = static_cast<T>(representable[(i - tileOffsets[tile]) % representable.size()]);
            __int128 index = inputs[0][i];
            __int128 divisor = size;
            expected[i] = static_cast<int64_t>((index % divisor + divisor) % divisor);
        }
    }
    RunLinearIndexV2(inputs, {size}, {1}, expected);
}
} // namespace

TEST_F(linear_index_v2_test, precision_ValidIndexBoundaries)
{
    // 13103685 and 16000008 reproduce reciprocal-multiplication rounding even
    // though size and size - 1 are both exactly representable in float32.
    for (int32_t size : {1, 2, 3, 41, 43, 13103685, 16000008, FP32_EXACT_INTEGER_LIMIT, FP32_EXACT_INTEGER_LIMIT + 1,
                         INT32_MAX_VALUE}) {
        CheckLinearIndexV2<int32_t>({size}, {1});
        CheckLinearIndexV2<int64_t>({size}, {1});
    }
}

TEST_F(linear_index_v2_test, precision_MultipleIndicesAndStrides)
{
    CheckLinearIndexV2<int32_t>({41, 43}, {43, 1});
    CheckLinearIndexV2<int64_t>({41, 43}, {43, 1});
    CheckLinearIndexV2<int32_t>({3, 41, 43}, {1763, 43, 1});
    CheckLinearIndexV2<int64_t>({3, 41, 43}, {1763, 43, 1});
    CheckLinearIndexV2<int32_t>({2, 3, 5, 7, 2, 3, 5, 7}, {22050, 7350, 1470, 210, 105, 35, 7, 1});
    CheckLinearIndexV2<int64_t>({2, 3, 5, 7, 2, 3, 5, 7}, {22050, 7350, 1470, 210, 105, 35, 7, 1});
}

TEST_F(linear_index_v2_test, precision_LinearIndexNearInt32Limit)
{
    constexpr int32_t rowCount = int32_t{1} << 15;
    constexpr int32_t columnCount = rowCount - 1;
    constexpr int32_t matrixElements = rowCount * columnCount;
    // The maximum combined index is 2147418111, still within INT32 range.
    CheckLinearIndexV2<int32_t>({2, rowCount, columnCount}, {matrixElements, columnCount, 1});
    CheckLinearIndexV2<int64_t>({2, rowCount, columnCount}, {matrixElements, columnCount, 1});
}

TEST_F(linear_index_v2_test, precision_ExtendedModuloCompatibility)
{
    constexpr int32_t maxStride = INT32_MAX_VALUE;
    constexpr int32_t minStride = INT32_MIN_VALUE;
    for (int32_t size : {0, 1, -1, 41, 43, -41, -43, maxStride, minStride}) {
        SCOPED_TRACE(testing::Message() << "size=" << size);
        CheckExtendedModulo<int32_t>({size}, {maxStride});
        CheckExtendedModulo<int64_t>({size}, {maxStride});
    }
    CheckExtendedModulo<int32_t>({43, -41, 0}, {maxStride, minStride, 3});
    CheckExtendedModulo<int64_t>({43, -41, 0}, {maxStride, minStride, 3});
}

TEST_F(linear_index_v2_test, precision_NormalizationGateBoundaries)
{
    constexpr int64_t boundarySpacing = FP32_SPACING_NEAR_INT32_MAX;
    constexpr int64_t halfBoundarySpacing = boundarySpacing / 2;
    // Three configurations per size and dtype. The first contains only values
    // inside the normalization interval, including near INT32_MAX; the others
    // isolate the exact endpoints and float-rounding neighbours on both sides.
    for (int32_t size :
         {FP32_EXACT_HALF_INTEGER_LIMIT - 1, FP32_EXACT_HALF_INTEGER_LIMIT, FP32_EXACT_HALF_INTEGER_LIMIT + 1, 16000008,
          FP32_EXACT_INTEGER_LIMIT - 1, FP32_EXACT_INTEGER_LIMIT, FP32_EXACT_INTEGER_LIMIT + 1,
          INT32_MAX_VALUE - FP32_SPACING_NEAR_INT32_MAX, INT32_MAX_VALUE}) {
        const int64_t dimensionSize = size;
        const std::vector<std::vector<std::vector<int64_t>>> groups = {
            {{dimensionSize - boundarySpacing, dimensionSize - halfBoundarySpacing},
             {-dimensionSize + halfBoundarySpacing, -dimensionSize + boundarySpacing},
             {-2, 0, 2}},
            {{dimensionSize - 2, dimensionSize - 1, dimensionSize},
             {-dimensionSize, -dimensionSize + 1, -dimensionSize + 2},
             {dimensionSize + 1, dimensionSize + 2}},
            {{dimensionSize + halfBoundarySpacing, dimensionSize + boundarySpacing},
             {-dimensionSize - 1, -dimensionSize - 2, -dimensionSize - halfBoundarySpacing,
              -dimensionSize - boundarySpacing},
             {-dimensionSize, dimensionSize, 0}}};
        for (size_t group = 0; group < groups.size(); ++group) {
            SCOPED_TRACE(testing::Message() << "large-boundary group=" << group);
            CheckNormalizationGateTiles<int32_t>(size, groups[group]);
            CheckNormalizationGateTiles<int64_t>(size, groups[group]);
        }
    }
    for (int32_t size : {2, 3, 41}) {
        const int64_t dimensionSize = size;
        const std::vector<std::vector<std::vector<int64_t>>> groups = {
            {{0, 1}, {-dimensionSize, -dimensionSize + 1}, {-1, 0, 1}},
            {{dimensionSize - 1, dimensionSize, dimensionSize + 1},
             {-dimensionSize - 1, -dimensionSize, -dimensionSize + 1},
             {-2 * dimensionSize, 0, 2 * dimensionSize}},
            {{2 * dimensionSize - 1, 2 * dimensionSize, 2 * dimensionSize + 1, 5 * dimensionSize + 1},
             {-2 * dimensionSize - 1, -2 * dimensionSize, -2 * dimensionSize + 1, -5 * dimensionSize - 1},
             {-17 * dimensionSize - 1, 17 * dimensionSize + 1, 0}}};
        for (size_t group = 0; group < groups.size(); ++group) {
            SCOPED_TRACE(testing::Message() << "small-boundary group=" << group);
            CheckNormalizationGateTiles<int32_t>(size, groups[group]);
            CheckNormalizationGateTiles<int64_t>(size, groups[group]);
        }
    }
}
