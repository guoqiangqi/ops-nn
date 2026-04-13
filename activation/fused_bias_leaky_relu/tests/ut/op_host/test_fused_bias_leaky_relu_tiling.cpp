/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <cstring>
#include <cmath>
#include <set>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "fused_bias_leaky_relu_tiling_data.h"

namespace FusedBiasLeakyReluUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "FusedBiasLeakyRelu";

// CompileInfo (empty, matching the operator implementation)
struct FusedBiasLeakyReluCompileInfo {
} compileInfo;

// ============================================================================
// Helper: Build TilingContextPara with attributes
// ============================================================================
static gert::TilingContextPara BuildTilingContextPara(
    const std::initializer_list<int64_t>& xShape,
    const std::initializer_list<int64_t>& biasShape,
    const std::initializer_list<int64_t>& yShape,
    ge::DataType dtype,
    float negativeSlope,
    float scale,
    uint64_t maxAIVNum = 24,
    uint64_t ubSize = 262144,
    uint64_t tilingDataMaxSize = 4096)
{
    gert::StorageShape xSS = {xShape, xShape};
    gert::StorageShape biasSS = {biasShape, biasShape};
    gert::StorageShape ySS = {yShape, yShape};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc = {
        {xSS, dtype, ge::FORMAT_ND},
        {biasSS, dtype, ge::FORMAT_ND}
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc = {
        {ySS, dtype, ge::FORMAT_ND}
    };

    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"negative_slope", Ops::Math::AnyValue::CreateFrom<float>(negativeSlope)},
        {"scale", Ops::Math::AnyValue::CreateFrom<float>(scale)}
    };

    return gert::TilingContextPara(
        OP_NAME,
        inputTensorDesc,
        outputTensorDesc,
        attrs,
        &compileInfo,
        maxAIVNum,
        ubSize,
        tilingDataMaxSize);
}

// ============================================================================
// Helper: Extract TilingData from raw bytes
// ============================================================================
static FusedBiasLeakyReluTilingData ExtractTilingData(const TilingInfo& tilingInfo)
{
    FusedBiasLeakyReluTilingData td;
    EXPECT_GE(tilingInfo.tilingDataSize, sizeof(FusedBiasLeakyReluTilingData));
    std::memcpy(&td, tilingInfo.tilingData.get(), sizeof(FusedBiasLeakyReluTilingData));
    return td;
}

// ============================================================================
// Test Class: FusedBiasLeakyReluTilingTest
// ============================================================================
class FusedBiasLeakyReluTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FusedBiasLeakyReluTilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FusedBiasLeakyReluTilingTest TearDown." << std::endl;
    }
};

// ============================================================================
// Test Case 1: Basic float16, small shape, single buffer
//   shape = {1, 1024}, totalNum = 1024, coreNum = 24
//   Expected: single buffer, blockFactor = 48, ubFactor = 43680
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float16_small_shape_single_buffer)
{
    float negativeSlope = 0.2f;
    float scale = 1.0f;

    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    // Verify core tiling computation
    EXPECT_EQ(td.totalNum, 1024);

    // blockFactor = CeilAlign(CeilDiv(1024, 24), 16) = CeilAlign(43, 16) = 48
    EXPECT_EQ(td.blockFactor, 48);

    // usedCoreNum = CeilDiv(1024, 48) = 22
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(22));

    // Single buffer: loopCountIfDouble = CeilDiv(48, 262144/2/6) = 1 < 2
    // bufferNum = 3, ubFactor = FloorAlign(262144/2/3, 16) = FloorAlign(43690, 16) = 43680
    EXPECT_EQ(td.ubFactor, 43680);

    // Verify attributes are passed correctly
    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 2: Basic float32, small shape, single buffer
//   shape = {1, 1024}, totalNum = 1024, coreNum = 24
//   Expected: single buffer, blockFactor = 48, ubFactor = 21840
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float32_small_shape_single_buffer)
{
    float negativeSlope = 0.1f;
    float scale = 2.0f;

    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    // Verify tiling for float32
    EXPECT_EQ(td.totalNum, 1024);

    // float32: typeSize=4, ubBlockSize=8
    // blockFactor = CeilAlign(CeilDiv(1024, 24), 8) = CeilAlign(43, 8) = 48
    EXPECT_EQ(td.blockFactor, 48);

    // usedCoreNum = CeilDiv(1024, 48) = 22
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(22));

    // Single buffer: loopCountIfDouble = CeilDiv(48, 262144/4/6) = CeilDiv(48, 10922) = 1 < 2
    // bufferNum = 3, ubFactor = FloorAlign(262144/4/3, 8) = FloorAlign(21845, 8) = 21840
    EXPECT_EQ(td.ubFactor, 21840);

    // Verify attributes
    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 3: Large shape triggering double buffer (float16)
//   shape = {1024, 1024}, totalNum = 1048576, coreNum = 24
//   Expected: double buffer
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float16_large_shape_double_buffer)
{
    float negativeSlope = 0.01f;
    float scale = 1.0f;
    int64_t totalNum = 1024 * 1024; // 1048576

    auto para = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, totalNum);

    // float16: typeSize=2, ubBlockSize=16
    // blockFactor = CeilAlign(CeilDiv(1048576, 24), 16) = CeilAlign(43691, 16) = 43696
    EXPECT_EQ(td.blockFactor, 43696);

    // usedCoreNum = CeilDiv(1048576, 43696) = 24
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(24));

    // Double buffer check:
    // loopCountIfDouble = CeilDiv(43696, 262144/2/6) = CeilDiv(43696, 21845) = 3 >= 2
    // So useDoubleBuffer = 1
    // bufferNum = 6, ubFactor = FloorAlign(262144/2/6, 16) = FloorAlign(21845, 16) = 21840
    EXPECT_EQ(td.ubFactor, 21840);

    // Verify attributes
    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 4: Single element (boundary case)
//   shape = {1}, totalNum = 1, coreNum = 24
//   Expected: single buffer, single core, blockFactor = 16
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float16_single_element)
{
    float negativeSlope = 0.5f;
    float scale = 3.0f;

    auto para = BuildTilingContextPara(
        {1}, {1}, {1},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 1);

    // blockFactor = CeilAlign(CeilDiv(1, 24), 16) = CeilAlign(1, 16) = 16
    EXPECT_EQ(td.blockFactor, 16);

    // usedCoreNum = CeilDiv(1, 16) = 1
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(1));

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 5: Verify blockFactor alignment (float32)
//   shape = {100}, totalNum = 100, coreNum = 24
//   CeilDiv(100, 24) = 5, CeilAlign(5, 8) = 8
//   usedCoreNum = CeilDiv(100, 8) = 13
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float32_blockfactor_alignment)
{
    float negativeSlope = 0.0f;
    float scale = 1.0f;

    auto para = BuildTilingContextPara(
        {100}, {100}, {100},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 100);

    // float32: ubBlockSize = 8
    // blockFactor = CeilAlign(CeilDiv(100, 24), 8) = CeilAlign(5, 8) = 8
    EXPECT_EQ(td.blockFactor, 8);

    // usedCoreNum = CeilDiv(100, 8) = 13
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(13));

    // Verify negativeSlope = 0 is handled correctly
    EXPECT_FLOAT_EQ(td.negativeSlope, 0.0f);
    EXPECT_FLOAT_EQ(td.scale, 1.0f);
}

// ============================================================================
// Test Case 6: Multi-dimensional shape (3D)
//   shape = {2, 3, 4}, totalNum = 24, coreNum = 24
//   Each core gets 1 element minimum, but aligned to ubBlockSize
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float16_multidim_shape)
{
    float negativeSlope = 0.3f;
    float scale = 0.5f;

    auto para = BuildTilingContextPara(
        {2, 3, 4}, {2, 3, 4}, {2, 3, 4},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 24);

    // float16: ubBlockSize = 16
    // blockFactor = CeilAlign(CeilDiv(24, 24), 16) = CeilAlign(1, 16) = 16
    EXPECT_EQ(td.blockFactor, 16);

    // usedCoreNum = CeilDiv(24, 16) = 2
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(2));

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 7: Large shape triggering double buffer (float32)
//   shape = {1024, 1024}, totalNum = 1048576, coreNum = 24
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float32_large_shape_double_buffer)
{
    float negativeSlope = 0.2f;
    float scale = 1.0f;
    int64_t totalNum = 1024 * 1024;

    auto para = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, totalNum);

    // float32: typeSize=4, ubBlockSize=8
    // blockFactor = CeilAlign(CeilDiv(1048576, 24), 8) = CeilAlign(43691, 8) = 43696
    EXPECT_EQ(td.blockFactor, 43696);

    // usedCoreNum = CeilDiv(1048576, 43696) = 24
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(24));

    // Double buffer: loopCountIfDouble = CeilDiv(43696, 262144/4/6) = CeilDiv(43696, 10922) = 5 >= 2
    // bufferNum = 6, ubFactor = FloorAlign(262144/4/6, 8) = FloorAlign(10922, 8) = 10920
    EXPECT_EQ(td.ubFactor, 10920);

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 8: Workspace should be 0 (no workspace needed)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, workspace_is_zero)
{
    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    // Workspace should be 0
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), static_cast<size_t>(1));
    EXPECT_EQ(tilingInfo.workspaceSizes[0], static_cast<int64_t>(0));
}

// ============================================================================
// Iteration 2: TilingKey Branch Coverage Tests
// ============================================================================

// ============================================================================
// Test Case 9: TilingKey consistency - fp16 single vs double buffer
//   Verify that fp16+single and fp16+double produce different tilingKey values.
//   Small shape -> single buffer; large shape -> double buffer.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_fp16_single_vs_double)
{
    // fp16 single buffer (small shape)
    auto paraSingle = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoSingle;
    ASSERT_TRUE(ExecuteTiling(paraSingle, infoSingle));

    // fp16 double buffer (large shape)
    auto paraDouble = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoDouble;
    ASSERT_TRUE(ExecuteTiling(paraDouble, infoDouble));

    // Different buffer modes must produce different tilingKey values
    EXPECT_NE(infoSingle.tilingKey, infoDouble.tilingKey);
}

// ============================================================================
// Test Case 10: TilingKey consistency - fp32 single vs double buffer
//   Verify that fp32+single and fp32+double produce different tilingKey values.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_fp32_single_vs_double)
{
    // fp32 single buffer (small shape)
    auto paraSingle = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, 0.1f, 1.0f, 24, 262144);

    TilingInfo infoSingle;
    ASSERT_TRUE(ExecuteTiling(paraSingle, infoSingle));

    // fp32 double buffer (large shape)
    auto paraDouble = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT, 0.1f, 1.0f, 24, 262144);

    TilingInfo infoDouble;
    ASSERT_TRUE(ExecuteTiling(paraDouble, infoDouble));

    // Different buffer modes must produce different tilingKey values
    EXPECT_NE(infoSingle.tilingKey, infoDouble.tilingKey);
}

// ============================================================================
// Test Case 11: TilingKey consistency - fp16 vs fp32 (same buffer mode)
//   Verify that fp16 and fp32 produce different tilingKey values
//   when both use single buffer.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_fp16_vs_fp32_single_buffer)
{
    // fp16 single buffer
    auto paraFp16 = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoFp16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));

    // fp32 single buffer
    auto paraFp32 = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoFp32;
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));

    // Different dtypes must produce different tilingKey values
    EXPECT_NE(infoFp16.tilingKey, infoFp32.tilingKey);
}

// ============================================================================
// Test Case 12: TilingKey consistency - fp16 vs fp32 (same buffer mode)
//   Verify that fp16 and fp32 produce different tilingKey values
//   when both use double buffer.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_fp16_vs_fp32_double_buffer)
{
    // fp16 double buffer
    auto paraFp16 = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoFp16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));

    // fp32 double buffer
    auto paraFp32 = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo infoFp32;
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));

    // Different dtypes must produce different tilingKey values
    EXPECT_NE(infoFp16.tilingKey, infoFp32.tilingKey);
}

// ============================================================================
// Test Case 13: All 4 TilingKey branches are distinct
//   Verify that all 4 combinations produce 4 distinct tilingKey values:
//   (fp16, single), (fp16, double), (fp32, single), (fp32, double)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_all_four_branches_distinct)
{
    // fp16 single buffer
    auto para1 = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);
    TilingInfo info1;
    ASSERT_TRUE(ExecuteTiling(para1, info1));

    // fp16 double buffer
    auto para2 = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);
    TilingInfo info2;
    ASSERT_TRUE(ExecuteTiling(para2, info2));

    // fp32 single buffer
    auto para3 = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);
    TilingInfo info3;
    ASSERT_TRUE(ExecuteTiling(para3, info3));

    // fp32 double buffer
    auto para4 = BuildTilingContextPara(
        {1024, 1024}, {1024, 1024}, {1024, 1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);
    TilingInfo info4;
    ASSERT_TRUE(ExecuteTiling(para4, info4));

    // All 4 keys must be distinct
    std::set<int64_t> keys = {info1.tilingKey, info2.tilingKey, info3.tilingKey, info4.tilingKey};
    EXPECT_EQ(keys.size(), static_cast<size_t>(4))
        << "Expected 4 distinct tilingKey values, got: "
        << info1.tilingKey << ", " << info2.tilingKey << ", "
        << info3.tilingKey << ", " << info4.tilingKey;
}

// ============================================================================
// Iteration 2: Double Buffer Boundary Threshold Tests
// ============================================================================

// ============================================================================
// Test Case 14: Double buffer boundary - fp16, just below threshold
//   For fp16 with 24 cores, ubSize=262144:
//   ubCapacityDouble = ubSize / typeSize / (TENSOR_NUM * 2) = 262144 / 2 / 6 = 21845
//   Double buffer triggers when CeilDiv(blockFactor, 21845) >= 2,
//   i.e., when blockFactor > 21845.
//   With totalNum such that blockFactor = 21840 (aligned to 16), single buffer expected.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, double_buffer_boundary_fp16_below)
{
    // We need blockFactor <= 21845 to stay in single buffer.
    // With coreNum=1 (to make blockFactor = CeilAlign(totalNum, 16)):
    // Set totalNum = 21840 (already aligned to 16), blockFactor = 21840.
    // loopCountIfDouble = CeilDiv(21840, 21845) = 1 < 2 -> single buffer
    auto para = BuildTilingContextPara(
        {21840}, {21840}, {21840},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 21840);
    // coreNum=1 -> blockFactor = CeilAlign(CeilDiv(21840, 1), 16) = CeilAlign(21840, 16) = 21840
    EXPECT_EQ(td.blockFactor, 21840);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // loopCountIfDouble = CeilDiv(21840, 21845) = 1 < 2 -> single buffer
    // bufferNum = 3, ubFactor = FloorAlign(262144/2/3, 16) = FloorAlign(43690, 16) = 43680
    EXPECT_EQ(td.ubFactor, 43680);
}

// ============================================================================
// Test Case 15: Double buffer boundary - fp16, just above threshold
//   blockFactor = 21856 (next aligned value above 21845)
//   loopCountIfDouble = CeilDiv(21856, 21845) = 2 >= 2 -> double buffer
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, double_buffer_boundary_fp16_above)
{
    // With coreNum=1, totalNum = 21856 (aligned to 16), blockFactor = 21856
    // loopCountIfDouble = CeilDiv(21856, 21845) = 2 >= 2 -> double buffer
    auto para = BuildTilingContextPara(
        {21856}, {21856}, {21856},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 21856);
    EXPECT_EQ(td.blockFactor, 21856);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Double buffer enabled: bufferNum = 6
    // ubFactor = FloorAlign(262144/2/6, 16) = FloorAlign(21845, 16) = 21840
    EXPECT_EQ(td.ubFactor, 21840);
}

// ============================================================================
// Test Case 16: Double buffer boundary - fp32, just below threshold
//   For fp32: ubCapacityDouble = 262144 / 4 / 6 = 10922
//   Single buffer when blockFactor <= 10922.
//   With coreNum=1, totalNum = 10920 (aligned to 8), blockFactor = 10920
//   loopCountIfDouble = CeilDiv(10920, 10922) = 1 < 2 -> single buffer
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, double_buffer_boundary_fp32_below)
{
    auto para = BuildTilingContextPara(
        {10920}, {10920}, {10920},
        ge::DT_FLOAT, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 10920);
    EXPECT_EQ(td.blockFactor, 10920);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Single buffer: bufferNum = 3
    // ubFactor = FloorAlign(262144/4/3, 8) = FloorAlign(21845, 8) = 21840
    EXPECT_EQ(td.ubFactor, 21840);
}

// ============================================================================
// Test Case 17: Double buffer boundary - fp32, just above threshold
//   With coreNum=1, totalNum = 10928 (next value aligned to 8 above 10922)
//   blockFactor = 10928
//   loopCountIfDouble = CeilDiv(10928, 10922) = 2 >= 2 -> double buffer
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, double_buffer_boundary_fp32_above)
{
    auto para = BuildTilingContextPara(
        {10928}, {10928}, {10928},
        ge::DT_FLOAT, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 10928);
    EXPECT_EQ(td.blockFactor, 10928);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Double buffer: bufferNum = 6
    // ubFactor = FloorAlign(262144/4/6, 8) = FloorAlign(10922, 8) = 10920
    EXPECT_EQ(td.ubFactor, 10920);
}

// ============================================================================
// Test Case 18: Double buffer boundary - verify tilingKey switches at boundary
//   Compare tilingKey of the below-threshold and above-threshold cases
//   to confirm that buffer mode switch actually changes the tilingKey.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, double_buffer_boundary_tilingkey_switch_fp16)
{
    // Below threshold (single buffer)
    auto paraBelow = BuildTilingContextPara(
        {21840}, {21840}, {21840},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);
    TilingInfo infoBelow;
    ASSERT_TRUE(ExecuteTiling(paraBelow, infoBelow));

    // Above threshold (double buffer)
    auto paraAbove = BuildTilingContextPara(
        {21856}, {21856}, {21856},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);
    TilingInfo infoAbove;
    ASSERT_TRUE(ExecuteTiling(paraAbove, infoAbove));

    // TilingKey must differ at the buffer mode boundary
    EXPECT_NE(infoBelow.tilingKey, infoAbove.tilingKey);
}

// ============================================================================
// Iteration 2: Dtype Switching Tests
// ============================================================================

// ============================================================================
// Test Case 19: Same shape, fp16 vs fp32 - ubFactor difference
//   With same shape and coreNum, fp16 gets larger ubFactor than fp32
//   because fp16 elements are smaller (2 bytes vs 4 bytes).
//   shape = {256, 256}, totalNum = 65536
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, dtype_switch_ubfactor_difference)
{
    int64_t totalNum = 256 * 256; // 65536

    // fp16
    auto paraFp16 = BuildTilingContextPara(
        {256, 256}, {256, 256}, {256, 256},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);
    TilingInfo infoFp16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));
    auto tdFp16 = ExtractTilingData(infoFp16);

    // fp32
    auto paraFp32 = BuildTilingContextPara(
        {256, 256}, {256, 256}, {256, 256},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);
    TilingInfo infoFp32;
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));
    auto tdFp32 = ExtractTilingData(infoFp32);

    EXPECT_EQ(tdFp16.totalNum, totalNum);
    EXPECT_EQ(tdFp32.totalNum, totalNum);

    // fp16 ubFactor should be larger than fp32 ubFactor
    // (same UB, smaller element size -> more elements fit)
    EXPECT_GT(tdFp16.ubFactor, tdFp32.ubFactor);
}

// ============================================================================
// Test Case 20: Same shape, dtype determines ubBlockSize alignment
//   Verify that blockFactor alignment differs: fp16 aligns to 16, fp32 to 8.
//   shape = {50}, totalNum = 50, coreNum = 24
//   fp16: CeilAlign(CeilDiv(50, 24), 16) = CeilAlign(3, 16) = 16
//   fp32: CeilAlign(CeilDiv(50, 24), 8) = CeilAlign(3, 8) = 8
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, dtype_switch_blockfactor_alignment)
{
    // fp16
    auto paraFp16 = BuildTilingContextPara(
        {50}, {50}, {50},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);
    TilingInfo infoFp16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));
    auto tdFp16 = ExtractTilingData(infoFp16);

    // fp32
    auto paraFp32 = BuildTilingContextPara(
        {50}, {50}, {50},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);
    TilingInfo infoFp32;
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));
    auto tdFp32 = ExtractTilingData(infoFp32);

    // fp16: blockFactor aligned to 16
    EXPECT_EQ(tdFp16.blockFactor, 16);
    // fp32: blockFactor aligned to 8
    EXPECT_EQ(tdFp32.blockFactor, 8);

    // Different alignment leads to different usedCoreNum
    // fp16: CeilDiv(50, 16) = 4
    EXPECT_EQ(infoFp16.blockNum, static_cast<size_t>(4));
    // fp32: CeilDiv(50, 8) = 7
    EXPECT_EQ(infoFp32.blockNum, static_cast<size_t>(7));
}

// ============================================================================
// Iteration 2: Attribute Edge Value Tests
// ============================================================================

// ============================================================================
// Test Case 21: Attribute negativeSlope = 0.0 (pure ReLU behavior)
//   When negativeSlope = 0, the operator behaves like ReLU + scale.
//   Tiling should not be affected; only verify attribute is passed correctly.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_negative_slope_zero)
{
    auto para = BuildTilingContextPara(
        {1, 2048}, {1, 2048}, {1, 2048},
        ge::DT_FLOAT, 0.0f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_FLOAT_EQ(td.negativeSlope, 0.0f);
    EXPECT_FLOAT_EQ(td.scale, 1.0f);
    EXPECT_EQ(td.totalNum, 2048);
}

// ============================================================================
// Test Case 22: Attribute scale = 0.0
//   Tiling should still work; the scale value is just passed through.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_scale_zero)
{
    auto para = BuildTilingContextPara(
        {1, 2048}, {1, 2048}, {1, 2048},
        ge::DT_FLOAT16, 0.2f, 0.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_FLOAT_EQ(td.negativeSlope, 0.2f);
    EXPECT_FLOAT_EQ(td.scale, 0.0f);
    EXPECT_EQ(td.totalNum, 2048);
}

// ============================================================================
// Test Case 23: Attribute negativeSlope = 1.0 (identity for negative region)
//   This effectively makes LeakyReLU behave like identity (no clipping).
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_negative_slope_one)
{
    auto para = BuildTilingContextPara(
        {1, 2048}, {1, 2048}, {1, 2048},
        ge::DT_FLOAT, 1.0f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_FLOAT_EQ(td.negativeSlope, 1.0f);
    EXPECT_FLOAT_EQ(td.scale, 1.0f);
}

// ============================================================================
// Test Case 24: Attribute with very small negativeSlope (near zero)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_negative_slope_very_small)
{
    float smallSlope = 1e-6f;
    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, smallSlope, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_FLOAT_EQ(td.negativeSlope, smallSlope);
}

// ============================================================================
// Test Case 25: Attribute with large scale value
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_large_scale)
{
    float largeScale = 1000.0f;
    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, largeScale, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_FLOAT_EQ(td.scale, largeScale);
}

// ============================================================================
// Iteration 2: Varied Core Count Tests
// ============================================================================

// ============================================================================
// Test Case 26: Single core configuration
//   coreNum=1, totalNum=1024 -> blockFactor = CeilAlign(1024, 16) = 1024
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, single_core_fp16)
{
    auto para = BuildTilingContextPara(
        {1024}, {1024}, {1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1024);
    // coreNum=1: blockFactor = CeilAlign(CeilDiv(1024, 1), 16) = 1024
    EXPECT_EQ(td.blockFactor, 1024);
    // usedCoreNum = CeilDiv(1024, 1024) = 1
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));
}

// ============================================================================
// Test Case 27: Large core count with small data
//   coreNum=24, totalNum=16 -> only 1 core used
//   fp16: blockFactor = CeilAlign(CeilDiv(16, 24), 16) = CeilAlign(1, 16) = 16
//   usedCoreNum = CeilDiv(16, 16) = 1
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, many_cores_small_data_fp16)
{
    auto para = BuildTilingContextPara(
        {16}, {16}, {16},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 16);
    EXPECT_EQ(td.blockFactor, 16);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));
}

// ============================================================================
// Test Case 28: Different core count (coreNum=8) verifying split
//   coreNum=8, totalNum=1024, fp32
//   blockFactor = CeilAlign(CeilDiv(1024, 8), 8) = CeilAlign(128, 8) = 128
//   usedCoreNum = CeilDiv(1024, 128) = 8
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, core_count_8_fp32)
{
    auto para = BuildTilingContextPara(
        {1024}, {1024}, {1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 8, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1024);
    EXPECT_EQ(td.blockFactor, 128);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(8));
}

// ============================================================================
// Test Case 29: Different UB size (smaller UB)
//   ubSize=131072 (128KB instead of 256KB), fp32, coreNum=24
//   totalNum=1024 -> small, single buffer
//   ubFactor = FloorAlign(131072/4/3, 8) = FloorAlign(10922, 8) = 10920
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, smaller_ub_size_fp32)
{
    auto para = BuildTilingContextPara(
        {1024}, {1024}, {1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 131072);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1024);
    // Single buffer with smaller UB
    // ubFactor = FloorAlign(131072/4/3, 8) = FloorAlign(10922, 8) = 10920
    EXPECT_EQ(td.ubFactor, 10920);
}

// ============================================================================
// Test Case 30: Scalar input (0-dim tensor treated as 1 element)
//   The EnsureNotScalar function converts 0-dim to {1}.
//   totalNum = 1, single core, single buffer.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, float32_single_element)
{
    auto para = BuildTilingContextPara(
        {1}, {1}, {1},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1);
    // fp32: ubBlockSize = 8
    // blockFactor = CeilAlign(CeilDiv(1, 24), 8) = CeilAlign(1, 8) = 8
    EXPECT_EQ(td.blockFactor, 8);
    // usedCoreNum = CeilDiv(1, 8) = 1
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));
}

// ============================================================================
// Test Case 31: TilingKey same for same dtype+buffer mode but different shapes
//   Two shapes that both trigger single buffer with fp16 should produce
//   the same tilingKey value.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tilingkey_same_for_same_branch)
{
    // fp16 single buffer - shape A
    auto paraA = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);
    TilingInfo infoA;
    ASSERT_TRUE(ExecuteTiling(paraA, infoA));

    // fp16 single buffer - shape B (different shape, same branch)
    auto paraB = BuildTilingContextPara(
        {512}, {512}, {512},
        ge::DT_FLOAT16, 0.5f, 2.0f, 24, 262144);
    TilingInfo infoB;
    ASSERT_TRUE(ExecuteTiling(paraB, infoB));

    // Same dtype + same buffer mode -> same tilingKey
    EXPECT_EQ(infoA.tilingKey, infoB.tilingKey);
}

// ============================================================================
// Test Case 32: Large totalNum with tail core processing
//   totalNum = 1000, coreNum = 24, fp32
//   blockFactor = CeilAlign(CeilDiv(1000, 24), 8) = CeilAlign(42, 8) = 48
//   usedCoreNum = CeilDiv(1000, 48) = 21
//   Last core processes: 1000 - 48 * 20 = 40 elements (< blockFactor)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tail_core_processing_fp32)
{
    auto para = BuildTilingContextPara(
        {1000}, {1000}, {1000},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1000);
    // blockFactor = CeilAlign(CeilDiv(1000, 24), 8) = CeilAlign(42, 8) = 48
    EXPECT_EQ(td.blockFactor, 48);
    // usedCoreNum = CeilDiv(1000, 48) = 21
    EXPECT_EQ(info.blockNum, static_cast<size_t>(21));

    // Verify last core would handle 1000 - 48 * 20 = 40 elements
    int64_t tailCoreElements = td.totalNum - td.blockFactor * (static_cast<int64_t>(info.blockNum) - 1);
    EXPECT_EQ(tailCoreElements, 40);
    EXPECT_LT(tailCoreElements, td.blockFactor);
    EXPECT_GT(tailCoreElements, 0);
}

// ============================================================================
// Iteration 3: Empty Tensor Fast Path Tests
// ============================================================================

// ============================================================================
// Test Case 33: Empty tensor (totalNum=0) - fp16
//   shape = {0}, totalNum = 0
//   Expected: blockDim=0, blockFactor=0, ubFactor=0 (fast return path)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, empty_tensor_fp16)
{
    float negativeSlope = 0.2f;
    float scale = 1.0f;

    auto para = BuildTilingContextPara(
        {0}, {0}, {0},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    // Empty tensor fast path: all tiling params should be zero
    EXPECT_EQ(td.totalNum, 0);
    EXPECT_EQ(td.blockFactor, 0);
    EXPECT_EQ(td.ubFactor, 0);
    // blockDim should be 0 (no cores needed)
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(0));

    // Attributes should still be passed correctly
    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 34: Empty tensor (totalNum=0) - fp32
//   shape = {0}, totalNum = 0
//   Expected: blockDim=0, blockFactor=0, ubFactor=0 (fast return path)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, empty_tensor_fp32)
{
    float negativeSlope = 0.5f;
    float scale = 2.0f;

    auto para = BuildTilingContextPara(
        {0}, {0}, {0},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 0);
    EXPECT_EQ(td.blockFactor, 0);
    EXPECT_EQ(td.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(0));

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 35: Empty tensor with multi-dimensional shape (one dim = 0)
//   shape = {2, 0, 4}, totalNum = 0
//   Expected: fast return path with blockDim=0
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, empty_tensor_multidim)
{
    auto para = BuildTilingContextPara(
        {2, 0, 4}, {2, 0, 4}, {2, 0, 4},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 0);
    EXPECT_EQ(td.blockFactor, 0);
    EXPECT_EQ(td.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(0));
}

// ============================================================================
// Iteration 3: Extreme Attribute Tests
// ============================================================================

// ============================================================================
// Test Case 36: Negative negativeSlope value
//   A negative negativeSlope is mathematically valid (inverts behavior
//   for negative inputs). Tiling should pass it through unchanged.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_negative_slope_negative)
{
    float negativeSlope = -0.5f;
    float scale = 1.0f;

    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
    EXPECT_EQ(td.totalNum, 1024);
}

// ============================================================================
// Test Case 37: Negative scale value
//   Tiling does not validate attribute ranges; it passes values through.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_scale_negative)
{
    float negativeSlope = 0.2f;
    float scale = -3.14f;

    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT16, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Test Case 38: Both attributes at extreme values
//   negativeSlope = very large positive, scale = very small positive
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_extreme_combination)
{
    float negativeSlope = 100.0f;
    float scale = 1e-7f;

    auto para = BuildTilingContextPara(
        {1, 2048}, {1, 2048}, {1, 2048},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
    EXPECT_EQ(td.totalNum, 2048);
}

// ============================================================================
// Test Case 39: Default attribute values (negative_slope=0.2, scale=sqrt(2))
//   Verify the default values from OpDef declaration are handled correctly.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, attr_default_values)
{
    float negativeSlope = 0.2f;
    float scale = 1.414213562373f;

    auto para = BuildTilingContextPara(
        {1, 1024}, {1, 1024}, {1, 1024},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Iteration 3: DataCopyParams Boundary Tests
// ============================================================================

// ============================================================================
// Test Case 40: No tail - totalNum exactly divisible by ubFactor (fp16)
//   With coreNum=1, single buffer case:
//   Need totalNum small enough for single buffer: totalNum <= 21840
//   blockFactor = CeilAlign(totalNum, 16) = totalNum (if already aligned)
//   loopCountIfDouble = CeilDiv(21840, 21845) = 1 < 2 -> single buffer
//   ubFactor = FloorAlign(262144/2/3, 16) = 43680
//   Since blockFactor (21840) < ubFactor (43680): loopCount=0, tailNum=21840
//   Actually for exact division of blockFactor by ubFactor:
//   Use double buffer case: totalNum = 2*21840 = 43680
//   blockFactor = 43680, ubFactor = 21840, loopCount = 2, tailNum = 0
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, no_tail_exact_ubfactor_fp16)
{
    // Double buffer: ubFactor = 21840
    // totalNum = 43680 = 2 * 21840 -> exact division, no tail
    auto para = BuildTilingContextPara(
        {43680}, {43680}, {43680},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 43680);
    EXPECT_EQ(td.blockFactor, 43680);
    // Double buffer: CeilDiv(43680, 21845) = 3 >= 2 -> ubFactor = 21840
    EXPECT_EQ(td.ubFactor, 21840);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Kernel would compute: loopCount = 43680 / 21840 = 2, tailNum = 0
    int64_t loopCount = td.blockFactor / td.ubFactor;
    int64_t tailNum = td.blockFactor % td.ubFactor;
    EXPECT_EQ(loopCount, 2);
    EXPECT_EQ(tailNum, 0);
}

// ============================================================================
// Test Case 41: No tail - totalNum exactly divisible by ubFactor (fp32)
//   With coreNum=1, double buffer case:
//   ubFactor = FloorAlign(262144/4/6, 8) = 10920
//   totalNum = 2*10920 = 21840 -> blockFactor = 21840
//   loopCountIfDouble = CeilDiv(21840, 10922) = 3 >= 2 -> double buffer
//   loopCount = 21840 / 10920 = 2, tailNum = 0
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, no_tail_exact_ubfactor_fp32)
{
    auto para = BuildTilingContextPara(
        {21840}, {21840}, {21840},
        ge::DT_FLOAT, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 21840);
    EXPECT_EQ(td.blockFactor, 21840);
    // Double buffer: CeilDiv(21840, 10922) = 3 >= 2 -> ubFactor = 10920
    EXPECT_EQ(td.ubFactor, 10920);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    int64_t loopCount = td.blockFactor / td.ubFactor;
    int64_t tailNum = td.blockFactor % td.ubFactor;
    EXPECT_EQ(loopCount, 2);
    EXPECT_EQ(tailNum, 0);
}

// ============================================================================
// Test Case 42: Multiple UB loops with exact division (no tail, double buffer)
//   fp16, coreNum=1, totalNum = 2 * 21840 = 43680
//   Double buffer: ubFactor = 21840
//   loopCount = 43680 / 21840 = 2, tailNum = 0
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, no_tail_double_buffer_exact_fp16)
{
    // totalNum = 43680 triggers double buffer with coreNum=1
    // blockFactor = 43680, loopCountIfDouble = CeilDiv(43680, 21845) = 3 >= 2 -> double
    // ubFactor = 21840
    auto para = BuildTilingContextPara(
        {43680}, {43680}, {43680},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 43680);
    EXPECT_EQ(td.blockFactor, 43680);
    // Double buffer triggers because CeilDiv(43680, 21845) = 3 >= 2
    EXPECT_EQ(td.ubFactor, 21840);

    int64_t loopCount = td.blockFactor / td.ubFactor;
    int64_t tailNum = td.blockFactor % td.ubFactor;
    EXPECT_EQ(loopCount, 2);
    EXPECT_EQ(tailNum, 0);
}

// ============================================================================
// Test Case 43: Small tail - blockFactor just slightly over ubFactor
//   fp32, coreNum=1, totalNum = 21848 (aligned to 8)
//   Single buffer: ubFactor = 21840
//   loopCount = 21848 / 21840 = 1, tailNum = 8 (exactly one ubBlockSize)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, small_tail_one_block_fp32)
{
    auto para = BuildTilingContextPara(
        {21848}, {21848}, {21848},
        ge::DT_FLOAT, 0.2f, 1.0f, 1, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 21848);
    EXPECT_EQ(td.blockFactor, 21848);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Single buffer: loopCountIfDouble = CeilDiv(21848, 10922) = 3 >= 2 -> double
    // Actually, for fp32: ubCapacityDouble = 262144/4/6 = 10922
    // loopCountIfDouble = CeilDiv(21848, 10922) = 3 >= 2 -> double buffer
    // ubFactor = FloorAlign(262144/4/6, 8) = 10920
    EXPECT_EQ(td.ubFactor, 10920);

    int64_t loopCount = td.blockFactor / td.ubFactor;
    int64_t tailNum = td.blockFactor % td.ubFactor;
    EXPECT_EQ(loopCount, 2);
    EXPECT_EQ(tailNum, 8);  // Exactly one ubBlockSize (fp32: 32/4=8)
}

// ============================================================================
// Iteration 3: Large totalNum Tests
// ============================================================================

// ============================================================================
// Test Case 44: Very large totalNum (fp16)
//   shape = {4096, 4096}, totalNum = 16777216 (16M elements)
//   Verify tiling handles large shapes correctly.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, very_large_totalnum_fp16)
{
    int64_t totalNum = 4096LL * 4096;  // 16777216

    auto para = BuildTilingContextPara(
        {4096, 4096}, {4096, 4096}, {4096, 4096},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, totalNum);

    // fp16: ubBlockSize = 16
    // blockFactor = CeilAlign(CeilDiv(16777216, 24), 16) = CeilAlign(699051, 16) = 699056
    EXPECT_EQ(td.blockFactor, 699056);

    // usedCoreNum = CeilDiv(16777216, 699056) = 24
    EXPECT_EQ(info.blockNum, static_cast<size_t>(24));

    // Double buffer (loopCountIfDouble = CeilDiv(699056, 21845) = 33 >= 2)
    EXPECT_EQ(td.ubFactor, 21840);
}

// ============================================================================
// Test Case 45: Very large totalNum (fp32)
//   shape = {4096, 4096}, totalNum = 16777216 (16M elements)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, very_large_totalnum_fp32)
{
    int64_t totalNum = 4096LL * 4096;  // 16777216

    auto para = BuildTilingContextPara(
        {4096, 4096}, {4096, 4096}, {4096, 4096},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, totalNum);

    // fp32: ubBlockSize = 8
    // blockFactor = CeilAlign(CeilDiv(16777216, 24), 8) = CeilAlign(699051, 8) = 699056
    EXPECT_EQ(td.blockFactor, 699056);

    EXPECT_EQ(info.blockNum, static_cast<size_t>(24));

    // Double buffer
    EXPECT_EQ(td.ubFactor, 10920);
}

// ============================================================================
// Iteration 3: Exact Alignment Edge Cases
// ============================================================================

// ============================================================================
// Test Case 46: totalNum already aligned to ubBlockSize (fp16)
//   totalNum = 48 (divisible by 16), coreNum = 24
//   blockFactor = CeilAlign(CeilDiv(48, 24), 16) = CeilAlign(2, 16) = 16
//   usedCoreNum = CeilDiv(48, 16) = 3
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, aligned_totalnum_fp16)
{
    auto para = BuildTilingContextPara(
        {48}, {48}, {48},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 48);
    EXPECT_EQ(td.blockFactor, 16);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(3));
}

// ============================================================================
// Test Case 47: totalNum already aligned to ubBlockSize (fp32)
//   totalNum = 48 (divisible by 8), coreNum = 24
//   blockFactor = CeilAlign(CeilDiv(48, 24), 8) = CeilAlign(2, 8) = 8
//   usedCoreNum = CeilDiv(48, 8) = 6
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, aligned_totalnum_fp32)
{
    auto para = BuildTilingContextPara(
        {48}, {48}, {48},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 48);
    EXPECT_EQ(td.blockFactor, 8);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(6));
}

// ============================================================================
// Test Case 48: Exact core division (totalNum = coreNum * ubBlockSize)
//   totalNum = 24 * 16 = 384 (fp16), each core gets exactly 16 elements
//   blockFactor = CeilAlign(CeilDiv(384, 24), 16) = CeilAlign(16, 16) = 16
//   usedCoreNum = CeilDiv(384, 16) = 24 (all cores used)
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, exact_core_division_fp16)
{
    auto para = BuildTilingContextPara(
        {384}, {384}, {384},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 384);
    EXPECT_EQ(td.blockFactor, 16);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(24));
}

// ============================================================================
// Test Case 49: Exact core division (totalNum = coreNum * ubBlockSize)
//   totalNum = 24 * 8 = 192 (fp32), each core gets exactly 8 elements
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, exact_core_division_fp32)
{
    auto para = BuildTilingContextPara(
        {192}, {192}, {192},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 192);
    EXPECT_EQ(td.blockFactor, 8);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(24));
}

// ============================================================================
// Iteration 3: High-Dimensional Shape Tiling Tests
// ============================================================================

// ============================================================================
// Test Case 50: 5D shape tiling
//   shape = {2, 3, 4, 5, 6}, totalNum = 720
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tiling_5d_shape)
{
    int64_t totalNum = 2 * 3 * 4 * 5 * 6;  // 720

    auto para = BuildTilingContextPara(
        {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 4, 5, 6},
        ge::DT_FLOAT, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, totalNum);

    // fp32: ubBlockSize = 8
    // blockFactor = CeilAlign(CeilDiv(720, 24), 8) = CeilAlign(30, 8) = 32
    EXPECT_EQ(td.blockFactor, 32);

    // usedCoreNum = CeilDiv(720, 32) = 23
    EXPECT_EQ(info.blockNum, static_cast<size_t>(23));
}

// ============================================================================
// Test Case 51: 8D shape tiling (maximum supported dimension)
//   shape = {1, 2, 1, 3, 1, 2, 1, 4}, totalNum = 48
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, tiling_8d_shape)
{
    int64_t totalNum = 1 * 2 * 1 * 3 * 1 * 2 * 1 * 4;  // 48

    auto para = BuildTilingContextPara(
        {1, 2, 1, 3, 1, 2, 1, 4}, {1, 2, 1, 3, 1, 2, 1, 4}, {1, 2, 1, 3, 1, 2, 1, 4},
        ge::DT_FLOAT16, 0.2f, 1.0f, 24, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, totalNum);

    // fp16: ubBlockSize = 16
    // blockFactor = CeilAlign(CeilDiv(48, 24), 16) = CeilAlign(2, 16) = 16
    EXPECT_EQ(td.blockFactor, 16);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(3));
}

// ============================================================================
// Iteration 3: Empty Tensor + Attribute Combination
// ============================================================================

// ============================================================================
// Test Case 52: Empty tensor with extreme attributes
//   Verify empty tensor fast path still passes attributes through
//   even when attribute values are extreme.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, empty_tensor_extreme_attrs)
{
    float negativeSlope = -100.0f;
    float scale = 1e30f;

    auto para = BuildTilingContextPara(
        {0}, {0}, {0},
        ge::DT_FLOAT, negativeSlope, scale, 24, 262144);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));

    auto td = ExtractTilingData(tilingInfo);

    EXPECT_EQ(td.totalNum, 0);
    EXPECT_EQ(td.blockFactor, 0);
    EXPECT_EQ(td.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(0));
    EXPECT_FLOAT_EQ(td.negativeSlope, negativeSlope);
    EXPECT_FLOAT_EQ(td.scale, scale);
}

// ============================================================================
// Iteration 3: UB Size Boundary Tests
// ============================================================================

// ============================================================================
// Test Case 53: Very small UB size forcing many UB loops
//   ubSize = 1024 (very small), fp32, coreNum = 1, totalNum = 1024
//   typeSize=4, bufferNum=3 (single buffer)
//   ubFactor = FloorAlign(1024/4/3, 8) = FloorAlign(85, 8) = 80
//   loopCountIfDouble = CeilDiv(1024, 1024/4/6) = CeilDiv(1024, 42) = 25 >= 2
//   -> double buffer
//   ubFactor = FloorAlign(1024/4/6, 8) = FloorAlign(42, 8) = 40
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, very_small_ub_size_fp32)
{
    auto para = BuildTilingContextPara(
        {1024}, {1024}, {1024},
        ge::DT_FLOAT, 0.2f, 1.0f, 1, 1024);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1024);
    EXPECT_EQ(td.blockFactor, 1024);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // Double buffer because loopCountIfDouble >= 2
    // ubFactor = FloorAlign(1024/4/6, 8) = FloorAlign(42, 8) = 40
    EXPECT_EQ(td.ubFactor, 40);
}

// ============================================================================
// Test Case 54: Very small UB size with fp16
//   ubSize = 1024, fp16, coreNum = 1, totalNum = 1024
//   typeSize=2
//   loopCountIfDouble = CeilDiv(1024, 1024/2/6) = CeilDiv(1024, 85) = 13 >= 2
//   -> double buffer
//   ubFactor = FloorAlign(1024/2/6, 16) = FloorAlign(85, 16) = 80
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, very_small_ub_size_fp16)
{
    auto para = BuildTilingContextPara(
        {1024}, {1024}, {1024},
        ge::DT_FLOAT16, 0.2f, 1.0f, 1, 1024);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    EXPECT_EQ(td.totalNum, 1024);
    EXPECT_EQ(td.blockFactor, 1024);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(1));

    // ubFactor = FloorAlign(1024/2/6, 16) = FloorAlign(85, 16) = 80
    EXPECT_EQ(td.ubFactor, 80);
}

// ============================================================================
// Iteration 3: Consistency / Invariant Tests
// ============================================================================

// Helper lambda-style: verify UB capacity invariant for a single case
static void VerifyUbCapacity(
    const std::initializer_list<int64_t>& shape,
    ge::DataType dtype,
    int64_t typeSize,
    uint64_t ubSize)
{
    float negativeSlope = 0.2f;
    float scale = 1.0f;

    auto para = BuildTilingContextPara(shape, shape, shape, dtype, negativeSlope, scale, 24, ubSize);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    if (td.totalNum == 0) return;

    // Determine buffer mode from ubFactor
    int64_t singleBufUbFactor = (static_cast<int64_t>(ubSize) / typeSize / 3 / 16) * 16;
    int64_t bufferNum = (td.ubFactor == singleBufUbFactor) ? 3 : 6;

    int64_t ubUsage = td.ubFactor * bufferNum * typeSize;
    EXPECT_LE(ubUsage, static_cast<int64_t>(ubSize))
        << "UB overflow: ubFactor=" << td.ubFactor << ", bufferNum=" << bufferNum;
}

// ============================================================================
// Test Case 55: ubFactor * bufferNum * typeSize <= ubSize invariant (fp16)
//   Verify that the UB allocation never exceeds the UB capacity
//   across multiple representative shapes.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, ub_capacity_invariant_fp16)
{
    uint64_t ubSize = 262144;
    VerifyUbCapacity({1}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({16}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({1024}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({21840}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({21856}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({43680}, ge::DT_FLOAT16, 2, ubSize);
    VerifyUbCapacity({1024, 1024}, ge::DT_FLOAT16, 2, ubSize);
}

// Helper: verify blockFactor covers all data for a single case
static void VerifyBlockFactorCoverage(
    const std::initializer_list<int64_t>& shape,
    ge::DataType dtype,
    uint64_t coreNum)
{
    auto para = BuildTilingContextPara(shape, shape, shape, dtype, 0.2f, 1.0f, coreNum, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    auto td = ExtractTilingData(info);

    int64_t usedCoreNum = static_cast<int64_t>(info.blockNum);
    EXPECT_GE(td.blockFactor * usedCoreNum, td.totalNum)
        << "blockFactor * usedCoreNum < totalNum for totalNum=" << td.totalNum;

    if (usedCoreNum > 1) {
        EXPECT_LT(td.blockFactor * (usedCoreNum - 1), td.totalNum)
            << "Could use fewer cores for totalNum=" << td.totalNum;
    }
}

// ============================================================================
// Test Case 56: blockFactor >= totalNum/coreNum invariant
//   Verify that blockFactor is always >= CeilDiv(totalNum, coreNum).
//   This ensures no data is lost when distributing across cores.
// ============================================================================
TEST_F(FusedBiasLeakyReluTilingTest, blockfactor_covers_all_data)
{
    VerifyBlockFactorCoverage({1}, ge::DT_FLOAT16, 24);
    VerifyBlockFactorCoverage({16}, ge::DT_FLOAT16, 24);
    VerifyBlockFactorCoverage({50}, ge::DT_FLOAT, 24);
    VerifyBlockFactorCoverage({100}, ge::DT_FLOAT, 24);
    VerifyBlockFactorCoverage({1024}, ge::DT_FLOAT16, 24);
    VerifyBlockFactorCoverage({1024, 1024}, ge::DT_FLOAT, 24);
}

} // namespace FusedBiasLeakyReluUT
