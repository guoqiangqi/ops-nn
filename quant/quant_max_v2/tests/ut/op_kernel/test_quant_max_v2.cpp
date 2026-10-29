/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_max_v2.cpp
 * \brief Unit test for QuantMaxV2 op_kernel
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

// Directly include the kernel source so the templated entry point
// `quant_max_v2<RoundMode, QuantMode>(...)` is visible in this TU.
#include "../../../op_kernel/quant_max_v2.cpp"

// Borrow the production tiling-data layout instead of hand-copying it; a manual copy silently
// desynchronises whenever the real struct changes.
#include "../../../op_kernel/arch35/quant_max_v2_tiling_data.h"

namespace {

// Mirrors TPL_ROUND_MODE_* / TPL_QUANT_MODE_* from the op's struct.h. That header pulls in the
// host-side template argument machinery, which is not available in the kernel CPU simulator, so
// the two values the kernel entry depends on are restated here.
constexpr uint64_t TPL_ROUND_MODE_RINT = 0;
constexpr uint64_t TPL_ROUND_MODE_ROUND = 1;
constexpr uint64_t TPL_QUANT_MODE_STATIC = 0;
constexpr uint64_t TPL_QUANT_MODE_DYNAMIC = 1;
class quant_max_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "quant_max_v2_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "quant_max_v2_test TearDown" << std::endl; }
};

constexpr int64_t ALIGN_ELEM_FLOAT = 8;

int64_t AlignUp(int64_t value, int64_t align) { return (value + align - 1) / align * align; }

// Fills a QuantMaxV2TilingData using the same normalisation the host tiling applies.
void BuildTiling(QuantMaxV2TilingData& tiling, int64_t totalElements, int64_t dim1, int64_t numGroups,
                 bool isDynamic, bool hasGroupList, int64_t blockDim, float dstTypeMax = 448.0f)
{
    tiling.totalCoreNum = blockDim;
    tiling.actualCoreNum = blockDim;
    tiling.blockFactor = totalElements / blockDim;
    tiling.blockTailCoreNum = blockDim * tiling.blockFactor - totalElements;
    tiling.blockTailFactor = tiling.blockTailCoreNum == 0 ? tiling.blockFactor : tiling.blockFactor - 1;
    tiling.ubFactor = 256;
    tiling.dim1 = dim1;
    tiling.roundMode = 0;
    tiling.numGroups = numGroups;
    tiling.groupStride = AlignUp(numGroups, ALIGN_ELEM_FLOAT);
    tiling.isDynamic = isDynamic ? 1 : 0;
    tiling.hasGroupList = hasGroupList ? 1 : 0;
    tiling.dstTypeMax = dstTypeMax;
}

void* AllocTiling(const QuantMaxV2TilingData& tiling)
{
    auto* buffer = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(QuantMaxV2TilingData)));
    memcpy(buffer, &tiling, sizeof(QuantMaxV2TilingData));
    return buffer;
}

// Golden per-group amax over the flattened element space.
template <typename T>
void ComputeGroupedAmax(const T* data, const int64_t* groupList, int64_t numGroups, int64_t dim1, float* amaxOut)
{
    for (int64_t g = 0; g < numGroups; ++g) {
        int64_t groupStart = (g == 0) ? 0 : groupList[g - 1] * dim1;
        int64_t groupEnd = groupList[g] * dim1;
        float amax = 0.0f;
        for (int64_t i = groupStart; i < groupEnd; ++i) {
            float val = std::abs(static_cast<float>(data[i]));
            if (val > amax) {
                amax = val;
            }
        }
        amaxOut[g] = amax;
    }
}

// The kernel entry takes (x, scale, groupList, y, amax, yScale, workspace, tiling).
struct KernelArgs {
    GM_ADDR x;
    GM_ADDR scale;
    GM_ADDR groupList;
    GM_ADDR y;
    GM_ADDR amax;
    GM_ADDR yScale;
    GM_ADDR workspace;
    GM_ADDR tiling;
};

template <uint64_t RoundMode, uint64_t QuantMode>
void RunKernel(const KernelArgs& a, uint32_t blockDim)
{
    ICPU_SET_TILING_KEY(0);
    auto kernel = [](GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                     GM_ADDR workspace, GM_ADDR tiling) {
        ::quant_max_v2<RoundMode, QuantMode>(x, scale, groupList, y, amax, yScale, workspace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, a.x, a.scale, a.groupList, a.y, a.amax, a.yScale, a.workspace, a.tiling);
}

} // namespace

// Static quantization, FP32 -> FP8_E4M3FN, three groups, single core.
TEST_F(quant_max_v2_test, test_static_fp32_to_fp8_e4m3_3groups)
{
    constexpr int64_t numGroups = 3;
    constexpr int64_t dim1 = 128;
    constexpr int64_t totalElements = 6 * dim1;
    constexpr uint32_t blockDim = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(float)));
    auto* scale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        xData[i] = static_cast<float>(i % 1000) / 500.0f - 1.0f;
    }
    const float scaleVals[numGroups] = {1.0f, 0.5f, 2.0f};
    memcpy(scale, scaleVals, sizeof(scaleVals));
    const int64_t groupListVals[numGroups] = {2, 4, 6};
    memcpy(groupList, groupListVals, sizeof(groupListVals));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/false, /*hasGroupList=*/true, blockDim);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_STATIC>(
        {x, scale, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, groupListVals, numGroups, dim1, expected);
    const auto* amaxOut = reinterpret_cast<float*>(amax);
    for (int64_t g = 0; g < numGroups; ++g) {
        EXPECT_NEAR(amaxOut[g], expected[g], 0.01f) << "Group " << g << " amax mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Static quantization, FP32 -> FP8_E5M2, four groups, multi-core.
TEST_F(quant_max_v2_test, test_static_fp32_to_fp8_e5m2_4groups_multicore)
{
    constexpr int64_t numGroups = 4;
    constexpr int64_t dim1 = 64;
    constexpr int64_t totalElements = 8 * dim1;
    constexpr uint32_t blockDim = 4;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(float)));
    auto* scale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        xData[i] = static_cast<float>(i % 997) / 997.0f - 0.5f;
    }
    const float scaleVals[numGroups] = {1.0f, 1.0f, 1.0f, 1.0f};
    memcpy(scale, scaleVals, sizeof(scaleVals));
    const int64_t groupListVals[numGroups] = {2, 4, 6, 8};
    memcpy(groupList, groupListVals, sizeof(groupListVals));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/false, /*hasGroupList=*/true, blockDim);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_STATIC>(
        {x, scale, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, groupListVals, numGroups, dim1, expected);
    const auto* amaxOut = reinterpret_cast<float*>(amax);
    for (int64_t g = 0; g < numGroups; ++g) {
        EXPECT_NEAR(amaxOut[g], expected[g], 0.01f) << "Group " << g << " amax mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Single group degenerates to per-tensor behaviour.
TEST_F(quant_max_v2_test, test_static_fp32_single_group)
{
    constexpr int64_t numGroups = 1;
    constexpr int64_t dim1 = 128;
    constexpr int64_t totalElements = 4 * dim1;
    constexpr uint32_t blockDim = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(float)));
    auto* scale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        xData[i] = static_cast<float>(i % 500) / 100.0f - 2.5f;
    }
    const float scaleVal = 0.5f;
    memcpy(scale, &scaleVal, sizeof(scaleVal));
    const int64_t groupListVal = 4;
    memcpy(groupList, &groupListVal, sizeof(groupListVal));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/false, /*hasGroupList=*/true, blockDim);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_STATIC>(
        {x, scale, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, &groupListVal, numGroups, dim1, expected);
    EXPECT_NEAR(reinterpret_cast<float*>(amax)[0], expected[0], 0.01f);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Uneven group sizes spread across two cores.
TEST_F(quant_max_v2_test, test_static_fp32_uneven_groups)
{
    constexpr int64_t numGroups = 3;
    constexpr int64_t dim1 = 128;
    constexpr int64_t totalElements = 10 * dim1;
    constexpr uint32_t blockDim = 2;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(float)));
    auto* scale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        xData[i] = static_cast<float>(i % 811) / 81.1f - 5.0f;
    }
    const float scaleVals[numGroups] = {0.1f, 0.2f, 0.3f};
    memcpy(scale, scaleVals, sizeof(scaleVals));
    const int64_t groupListVals[numGroups] = {3, 7, 10};
    memcpy(groupList, groupListVals, sizeof(groupListVals));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/false, /*hasGroupList=*/true, blockDim);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_STATIC>(
        {x, scale, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, groupListVals, numGroups, dim1, expected);
    const auto* amaxOut = reinterpret_cast<float*>(amax);
    for (int64_t g = 0; g < numGroups; ++g) {
        EXPECT_NEAR(amaxOut[g], expected[g], 0.01f) << "Group " << g << " amax mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Dynamic per-tensor: the zero group must not divide by zero, and y_scale must be emitted.
TEST_F(quant_max_v2_test, test_dynamic_per_tensor_zero_guard)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    constexpr int64_t elements = 128;
    constexpr uint32_t blockDim = 1;

    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(elements * sizeof(float)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(elements));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(float)));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* input = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < elements; ++i) {
        input[i] = 0.0f;
    }

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, elements, 32, /*numGroups=*/1, /*isDynamic=*/true, /*hasGroupList=*/false, blockDim);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    KernelArgs args{x, nullptr, nullptr, y, amax, yScale, workspace, tilingAddr};
    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_DYNAMIC>(args, blockDim);

    EXPECT_FLOAT_EQ(*reinterpret_cast<float*>(amax), 0.0f);
    EXPECT_FLOAT_EQ(*reinterpret_cast<float*>(yScale), 0.0f);
    for (int64_t i = 0; i < elements; ++i) {
        EXPECT_EQ(y[i], 0);
    }

    input[0] = 2.0f;
    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_DYNAMIC>(args, blockDim);

    EXPECT_FLOAT_EQ(*reinterpret_cast<float*>(amax), 2.0f);
    // y_scale = amax / dst_type_max
    EXPECT_NEAR(*reinterpret_cast<float*>(yScale), 2.0f / 448.0f, 1e-6f);
    EXPECT_NE(y[0], 0);
    for (int64_t i = 1; i < elements; ++i) {
        EXPECT_EQ(y[i], 0);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Dynamic per-group: every group resolves its own q, amax and y_scale.
TEST_F(quant_max_v2_test, test_dynamic_per_group_multicore)
{
    constexpr int64_t numGroups = 4;
    constexpr int64_t dim1 = 64;
    constexpr int64_t totalElements = 8 * dim1;
    constexpr uint32_t blockDim = 4;
    constexpr float dstTypeMax = 448.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(float)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        // Scale each group differently so a wrong cross-core merge is visible.
        const int64_t group = i / (2 * dim1);
        xData[i] = (static_cast<float>(i % 313) / 313.0f - 0.5f) * static_cast<float>(group + 1);
    }
    const int64_t groupListVals[numGroups] = {2, 4, 6, 8};
    memcpy(groupList, groupListVals, sizeof(groupListVals));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/true, /*hasGroupList=*/true, blockDim,
                dstTypeMax);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_DYNAMIC>(
        {x, nullptr, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, groupListVals, numGroups, dim1, expected);
    const auto* amaxOut = reinterpret_cast<float*>(amax);
    const auto* yScaleOut = reinterpret_cast<float*>(yScale);
    for (int64_t g = 0; g < numGroups; ++g) {
        EXPECT_NEAR(amaxOut[g], expected[g], 0.01f) << "Group " << g << " amax mismatch";
        EXPECT_NEAR(yScaleOut[g], expected[g] / dstTypeMax, 1e-6f) << "Group " << g << " y_scale mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Dynamic BF16 takes the uint16 bit-pattern max path, then quantizes in a second pass.
TEST_F(quant_max_v2_test, test_dynamic_bf16_per_group)
{
    constexpr int64_t numGroups = 2;
    constexpr int64_t dim1 = 128;
    constexpr int64_t totalElements = 8 * dim1;
    constexpr uint32_t blockDim = 2;
    constexpr float dstTypeMax = 448.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint16_t)));
    auto* groupList = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(int64_t)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(totalElements * sizeof(uint8_t)));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(uint16_t)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    auto* xData = reinterpret_cast<bfloat16_t*>(x);
    for (int64_t i = 0; i < totalElements; ++i) {
        xData[i] = static_cast<bfloat16_t>(static_cast<float>(i % 257) / 128.0f - 1.0f);
    }
    const int64_t groupListVals[numGroups] = {4, 8};
    memcpy(groupList, groupListVals, sizeof(groupListVals));

    QuantMaxV2TilingData tiling{};
    BuildTiling(tiling, totalElements, dim1, numGroups, /*isDynamic=*/true, /*hasGroupList=*/true, blockDim,
                dstTypeMax);
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_DYNAMIC>(
        {x, nullptr, groupList, y, amax, yScale, workspace, tilingAddr}, blockDim);

    float expected[numGroups];
    ComputeGroupedAmax(xData, groupListVals, numGroups, dim1, expected);
    const auto* amaxOut = reinterpret_cast<bfloat16_t*>(amax);
    for (int64_t g = 0; g < numGroups; ++g) {
        EXPECT_NEAR(static_cast<float>(amaxOut[g]), expected[g], 0.1f) << "Group " << g << " amax mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(groupList);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}

// Empty input must not launch work but must still publish the (zero-length) scalar outputs.
TEST_F(quant_max_v2_test, test_empty_tensor)
{
    constexpr int64_t numGroups = 1;
    constexpr uint32_t blockDim = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(1));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(1));
    auto* amax = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));
    auto* yScale = static_cast<uint8_t*>(AscendC::GmAlloc(numGroups * sizeof(float)));

    QuantMaxV2TilingData tiling{};
    tiling.totalCoreNum = blockDim;
    tiling.actualCoreNum = 0;
    tiling.blockFactor = 0;
    tiling.blockTailFactor = 0;
    tiling.blockTailCoreNum = 0;
    tiling.ubFactor = 256;
    tiling.dim1 = 4;
    tiling.numGroups = numGroups;
    tiling.groupStride = AlignUp(numGroups, ALIGN_ELEM_FLOAT);
    tiling.isDynamic = 1;
    tiling.hasGroupList = 0;
    tiling.dstTypeMax = 448.0f;
    GM_ADDR tilingAddr = AllocTiling(tiling);

    RunKernel<TPL_ROUND_MODE_RINT, TPL_QUANT_MODE_DYNAMIC>(
        {x, nullptr, nullptr, y, amax, yScale, workspace, tilingAddr}, blockDim);

    // No elements means no work; the zero-initialised maxima are what the golden path expects.
    EXPECT_FLOAT_EQ(*reinterpret_cast<float*>(amax), 0.0f);
    EXPECT_FLOAT_EQ(*reinterpret_cast<float*>(yScale), 0.0f);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(amax);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingAddr);
}
