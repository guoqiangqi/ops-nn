/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_softsign_tiling.cpp
 * @brief Softsign tiling UT tests - Iteration 1 + Iteration 2 + Iteration 3 full coverage
 *
 * Iteration 1 test coverage:
 *   1. fp16 double-buffer tiling (core path for iteration 1)
 *   2. Empty tensor handling
 *   3. Scalar input handling
 *   4. Multi-core split correctness
 *   5. UB factor alignment correctness
 *
 * Iteration 2 test coverage (Tiling branch):
 *   6. fp32 single/double-buffer tiling correctness
 *   7. bf16 single/double-buffer tiling correctness (shared Cast layout with fp16)
 *   8. Multi-TilingKey branch switching correctness (6 template combos)
 *   9. Cross-dtype ubFactor comparison (fp16 and bf16 share Cast path, fp32 is direct)
 *
 * Iteration 3 test coverage (extreme edge cases and full-spec):
 *  10. Extreme large shape (stress ubFactor limit)
 *  11. Minimum shape (single element)
 *  12. Uniform multi-core split (totalNum % coreNum == 0)
 *  13. Just-one-more multi-core split (coreNum + 1 elements)
 *  14. Tail core smaller workload verification
 *  15. Prime-number shape (irregular split)
 *  16. All-dtype small-core scenarios
 *  17. Block factor boundary verification
 *  18. Cross-dtype TilingKey stability across shapes
 */

#include <iostream>
#include <cstring>
#include <set>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "softsign_tiling_data.h"

namespace SoftsignUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "Softsign";

// Ascend910B platform parameters
static constexpr uint64_t ASCEND910B_CORE_NUM = 20;
static constexpr uint64_t ASCEND910B_UB_SIZE = 196608;  // 192KB
static constexpr uint64_t TILING_DATA_MAX_SIZE = 4096;
static constexpr int64_t DOUBLE_BUFFER_THRESHOLD = 1024;

// ============================================================================
// Helper: Create TilingContextPara for Softsign (single input x, single output y)
// ============================================================================
struct SoftsignCompileInfo {} compileInfo;

static gert::TilingContextPara MakeSoftsignTilingPara(
    std::initializer_list<int64_t> xShape,
    ge::DataType dtype,
    uint64_t coreNum = ASCEND910B_CORE_NUM,
    uint64_t ubSize = ASCEND910B_UB_SIZE)
{
    gert::StorageShape inputShape = {xShape, xShape};
    gert::StorageShape outputShape = {xShape, xShape};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{outputShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

    return gert::TilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        coreNum,
        ubSize,
        TILING_DATA_MAX_SIZE);
}

// ============================================================================
// Helper: Execute tiling and extract SoftsignTilingData
// ============================================================================
static bool RunTilingAndGetData(
    const gert::TilingContextPara& para,
    TilingInfo& tilingInfo,
    SoftsignTilingData& tilingData)
{
    bool ok = ExecuteTiling(para, tilingInfo);
    if (!ok) return false;
    if (tilingInfo.tilingDataSize < sizeof(SoftsignTilingData)) return false;
    std::memcpy(&tilingData, tilingInfo.tilingData.get(), sizeof(SoftsignTilingData));
    return true;
}

// Helper: CeilDiv for expected value computation
static int64_t CeilDiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// Helper: FloorAlign for expected value computation
static int64_t FloorAlign(int64_t x, int64_t align) {
    return align == 0 ? 0 : x / align * align;
}

// Helper: Compute expected bytesPerElement for a given dtype and buffer mode
// Mirrors the logic in softsign_tiling.cpp
// NOTE: After the fp16 Cast-path migration, fp16 and bf16 share the same layout:
//   - 2 TIn (2-byte) buffers (in/out with BUFFER_NUM) + 3 float (4-byte) buffers (castIn/tmp/calcOut)
//   - double buffer: 2*2*2 + 4*3 = 20 bytes/element
//   - single buffer: 2*2*1 + 4*3 = 16 bytes/element
// fp32 keeps the direct compute layout (no Cast).
static int64_t ComputeBytesPerElement(ge::DataType dtype, bool doubleBuffer) {
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        // fp16/bf16 Cast path: 2 TIn buffers (in/out with BUFFER_NUM) + 3 float buffers
        int64_t bufferNum = doubleBuffer ? 2 : 1;
        return static_cast<int64_t>(2) * 2 * bufferNum + static_cast<int64_t>(4) * 3;
    } else {
        // fp32 direct path: (in + tmp + out) with in/out having BUFFER_NUM copies
        int64_t bufferCount = doubleBuffer ? 5 : 3; // in*BN + tmp + out*BN
        return static_cast<int64_t>(4) * bufferCount;
    }
}

// Helper: Compute expected ubFactor given UB size, dtype, and buffer mode
// Uses alignment=32 (matching UT platform GetUbBlockSize return value)
static int64_t ComputeExpectedUbFactor(uint64_t ubSize, ge::DataType dtype, bool doubleBuffer) {
    int64_t bytesPerElement = ComputeBytesPerElement(dtype, doubleBuffer);
    return FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElement, 32);
}

// ============================================================================
// Test Class
// ============================================================================
class SoftsignTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftsignTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SoftsignTilingTest TearDown." << std::endl;
    }
};

// ============================================================================
// Test 1: fp16 double-buffer - core path (iteration 1 primary case)
// Shape: {8, 256} -> totalNum = 2048
// NOTE: fp16 now shares the Cast path with bf16.
//   bytesPerElement(double) = 2*2*2 + 4*3 = 20
// ============================================================================
TEST_F(SoftsignTilingTest, fp16_double_buffer_basic)
{
    auto para = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 8 * 256;  // 2048
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // fp16 Cast path double buffer: bytesPerElement = 2*2*2 + 4*3 = 20
    int64_t bytesPerElement = 20;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);

    // Verify workspace = 0
    ASSERT_GE(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
}

// ============================================================================
// Test 2: fp16 single-buffer (small data, totalNum <= 1024)
// Shape: {4, 128} -> totalNum = 512
// NOTE: fp16 now uses Cast path, bytesPerElement(single) = 2*2*1 + 4*3 = 16
// ============================================================================
TEST_F(SoftsignTilingTest, fp16_single_buffer_small)
{
    auto para = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 4 * 128;  // 512
    EXPECT_LE(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // fp16 Cast path single buffer: bytesPerElement = 2*2*1 + 4*3 = 16
    int64_t bytesPerElement = 16;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
}

// ============================================================================
// Test 3: fp16 double-buffer - large shape (multi-core stress)
// Shape: {1024, 1024} -> totalNum = 1048576
// NOTE: fp16 now uses Cast path, bytesPerElement(double) = 20
// ============================================================================
TEST_F(SoftsignTilingTest, fp16_double_buffer_large)
{
    auto para = MakeSoftsignTilingPara({1024, 1024}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 1024 * 1024;
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // fp16 Cast path double buffer: bytesPerElement = 20
    int64_t bytesPerElement = 20;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
    // All cores should be used for large data
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 4: fp16 exact threshold (totalNum == 1024, single buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, fp16_exact_threshold_single_buffer)
{
    auto para = MakeSoftsignTilingPara({32, 32}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 32 * 32;  // 1024
    EXPECT_EQ(totalNum, DOUBLE_BUFFER_THRESHOLD);

    // At threshold: single buffer (totalNum > 1024 triggers double, so 1024 is single)
    // fp16 Cast path single buffer: bytesPerElement = 16
    int64_t bytesPerElement = 16;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 5: fp16 just above threshold (totalNum == 1025, double buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, fp16_above_threshold_double_buffer)
{
    // Shape: {5, 205} -> totalNum = 1025
    auto para = MakeSoftsignTilingPara({5, 205}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 5 * 205;  // 1025
    EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);

    // Double buffer, fp16 Cast path: bytesPerElement = 20
    int64_t bytesPerElement = 20;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 6: Empty tensor (totalNum == 0)
// ============================================================================
TEST_F(SoftsignTilingTest, empty_tensor)
{
    // Shape: {0} -> totalNum = 0
    auto para = MakeSoftsignTilingPara({0}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 0);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // blockDim = 1 for empty tensor
}

// ============================================================================
// Test 7: Scalar input (shape {}) - treated as {1}
// ============================================================================
TEST_F(SoftsignTilingTest, scalar_input)
{
    // Scalar shape: {1} (EnsureNotScalar converts {} to {1})
    auto para = MakeSoftsignTilingPara({1}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 1);
    // Single buffer since totalNum(1) <= 1024
    // fp16 Cast path single buffer: bytesPerElement = 16
    int64_t bytesPerElement = 16;
    int64_t expectedUbFactor = FloorAlign(
        static_cast<int64_t>(ASCEND910B_UB_SIZE) / bytesPerElement, 32);

    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // Only 1 core needed for 1 element
}

// ============================================================================
// Test 8: Single core scenario (totalNum < coreNum)
// ============================================================================
TEST_F(SoftsignTilingTest, fewer_elements_than_cores)
{
    // Shape: {10} -> totalNum = 10, less than coreNum(20)
    auto para = MakeSoftsignTilingPara({10}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 10);
    // blockFactor = CeilDiv(10, 20) = 1
    EXPECT_EQ(tilingData.blockFactor, 1);
    // usedCoreNum = CeilDiv(10, 1) = 10
    EXPECT_EQ(tilingInfo.blockNum, 10u);
}

// ============================================================================
// Test 9: Multi-dimensional shape
// Shape: {2, 3, 4, 5} -> totalNum = 120
// ============================================================================
TEST_F(SoftsignTilingTest, multi_dim_shape)
{
    auto para = MakeSoftsignTilingPara({2, 3, 4, 5}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 2 * 3 * 4 * 5;  // 120
    EXPECT_EQ(tilingData.totalNum, totalNum);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
}

// ============================================================================
// Test 10: Tiling return status check (success case)
// Uses the standard ExecuteTestCase with expected workspace
// ============================================================================
TEST_F(SoftsignTilingTest, tiling_returns_success)
{
    auto para = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
}

// ============================================================================
// Iteration 2: fp32 Tiling Branch Tests
// ============================================================================

// ============================================================================
// Test 11: fp32 double-buffer basic
// Shape: {8, 256} -> totalNum = 2048 (> 1024 threshold)
// bytesPerElement = 4 * 5 = 20
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_double_buffer_basic)
{
    auto para = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 8 * 256;  // 2048
    EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);

    // After the fp16 Cast path migration, fp16 shares the Cast layout (20 bytes/elem)
    // with fp32 direct path (20 bytes/elem), so fp32 and fp16 double-buffer ubFactor are EQUAL.
    int64_t fp16UbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT16, true);
    EXPECT_EQ(expectedUbFactor, fp16UbFactor);

    ASSERT_GE(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
}

// ============================================================================
// Test 12: fp32 single-buffer (small data, totalNum <= 1024)
// Shape: {4, 128} -> totalNum = 512
// bytesPerElement = 4 * 3 = 12
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_single_buffer_small)
{
    auto para = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 4 * 128;  // 512
    EXPECT_LE(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // fp32 single buffer: bytesPerElement = 4 * 3 = 12
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, false);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
}

// ============================================================================
// Test 13: fp32 exact threshold (totalNum == 1024, single buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_exact_threshold_single_buffer)
{
    auto para = MakeSoftsignTilingPara({32, 32}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 32 * 32;  // 1024
    EXPECT_EQ(totalNum, DOUBLE_BUFFER_THRESHOLD);

    // At threshold: single buffer (condition is totalNum > 1024)
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, false);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 14: fp32 just above threshold (totalNum == 1025, double buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_above_threshold_double_buffer)
{
    auto para = MakeSoftsignTilingPara({5, 205}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 5 * 205;  // 1025
    EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);

    // Double buffer
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 15: fp32 large shape (multi-core full utilization)
// Shape: {1024, 1024} -> totalNum = 1048576
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_double_buffer_large)
{
    auto para = MakeSoftsignTilingPara({1024, 1024}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 1024 * 1024;
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    // All cores should be used for large data
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 16: fp32 empty tensor
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_empty_tensor)
{
    auto para = MakeSoftsignTilingPara({0}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 0);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// ============================================================================
// Iteration 2: bf16 Tiling Branch Tests
// ============================================================================

// ============================================================================
// Test 17: bf16 double-buffer basic
// Shape: {8, 256} -> totalNum = 2048 (> 1024 threshold)
// bytesPerElement = 2*2*2 + 4*3 = 20 (different formula from fp32's 4*5=20, same value)
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_double_buffer_basic)
{
    auto para = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 8 * 256;  // 2048
    EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // bf16 double buffer: bytesPerElement = 2*2*2 + 4*3 = 20
    int64_t expectedBytesPerElement = ComputeBytesPerElement(ge::DT_BF16, true);
    EXPECT_EQ(expectedBytesPerElement, 20);  // Verify our understanding: 8 + 12 = 20
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);

    ASSERT_GE(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
}

// ============================================================================
// Test 18: bf16 single-buffer (small data, totalNum <= 1024)
// Shape: {4, 128} -> totalNum = 512
// bytesPerElement = 2*2*1 + 4*3 = 16 (same as fp16 now that fp16 uses Cast path)
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_single_buffer_small)
{
    auto para = MakeSoftsignTilingPara({4, 128}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 4 * 128;  // 512
    EXPECT_LE(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUsedCoreNum = CeilDiv(totalNum, expectedBlockFactor);

    // bf16 single buffer: bytesPerElement = 2*2*1 + 4*3 = 16
    int64_t expectedBytesPerElement = ComputeBytesPerElement(ge::DT_BF16, false);
    EXPECT_EQ(expectedBytesPerElement, 16);  // Verify: 4 + 12 = 16
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, false);

    // After fp16 Cast path migration, fp16 and bf16 single-buffer ubFactor are EQUAL
    // (both: 16 bytes/elem, same Cast path layout)
    int64_t fp16SingleUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT16, false);
    EXPECT_EQ(expectedUbFactor, fp16SingleUbFactor);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
}

// ============================================================================
// Test 19: bf16 exact threshold (totalNum == 1024, single buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_exact_threshold_single_buffer)
{
    auto para = MakeSoftsignTilingPara({32, 32}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 32 * 32;  // 1024
    EXPECT_EQ(totalNum, DOUBLE_BUFFER_THRESHOLD);

    // At threshold: single buffer
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, false);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 20: bf16 just above threshold (totalNum == 1025, double buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_above_threshold_double_buffer)
{
    auto para = MakeSoftsignTilingPara({5, 205}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 5 * 205;  // 1025
    EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);

    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 21: bf16 large shape
// Shape: {1024, 1024} -> totalNum = 1048576
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_double_buffer_large)
{
    auto para = MakeSoftsignTilingPara({1024, 1024}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 1024 * 1024;
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 22: bf16 empty tensor
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_empty_tensor)
{
    auto para = MakeSoftsignTilingPara({0}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 0);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// ============================================================================
// Iteration 2: Multi-TilingKey Branch Switching Tests
// ============================================================================

// ============================================================================
// Test 23: TilingKey differs across dtypes (same shape, double buffer)
// Verifies that fp16, fp32, bf16 produce distinct TilingKey values
// ============================================================================
TEST_F(SoftsignTilingTest, tilingkey_differs_across_dtypes_double_buffer)
{
    // All use double-buffer (totalNum = 2048 > 1024)
    auto paraFp16 = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);
    auto paraFp32 = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);
    auto paraBf16 = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);

    TilingInfo infoFp16, infoFp32, infoBf16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));
    ASSERT_TRUE(ExecuteTiling(paraBf16, infoBf16));

    // All three should have distinct TilingKey values
    EXPECT_NE(infoFp16.tilingKey, infoFp32.tilingKey);
    EXPECT_NE(infoFp16.tilingKey, infoBf16.tilingKey);
    EXPECT_NE(infoFp32.tilingKey, infoBf16.tilingKey);
}

// ============================================================================
// Test 24: TilingKey differs across dtypes (same shape, single buffer)
// ============================================================================
TEST_F(SoftsignTilingTest, tilingkey_differs_across_dtypes_single_buffer)
{
    // All use single-buffer (totalNum = 512 <= 1024)
    auto paraFp16 = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT16);
    auto paraFp32 = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT);
    auto paraBf16 = MakeSoftsignTilingPara({4, 128}, ge::DT_BF16);

    TilingInfo infoFp16, infoFp32, infoBf16;
    ASSERT_TRUE(ExecuteTiling(paraFp16, infoFp16));
    ASSERT_TRUE(ExecuteTiling(paraFp32, infoFp32));
    ASSERT_TRUE(ExecuteTiling(paraBf16, infoBf16));

    // All three should have distinct TilingKey values
    EXPECT_NE(infoFp16.tilingKey, infoFp32.tilingKey);
    EXPECT_NE(infoFp16.tilingKey, infoBf16.tilingKey);
    EXPECT_NE(infoFp32.tilingKey, infoBf16.tilingKey);
}

// ============================================================================
// Test 25: TilingKey differs between single/double buffer for same dtype
// Verifies buffer mode switching for each dtype
// ============================================================================
TEST_F(SoftsignTilingTest, tilingkey_differs_between_buffer_modes)
{
    // fp16: single (totalNum=512) vs double (totalNum=2048)
    auto paraFp16Single = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT16);  // 512
    auto paraFp16Double = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);  // 2048

    TilingInfo infoFp16Single, infoFp16Double;
    ASSERT_TRUE(ExecuteTiling(paraFp16Single, infoFp16Single));
    ASSERT_TRUE(ExecuteTiling(paraFp16Double, infoFp16Double));
    EXPECT_NE(infoFp16Single.tilingKey, infoFp16Double.tilingKey);

    // fp32: single vs double
    auto paraFp32Single = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT);
    auto paraFp32Double = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);

    TilingInfo infoFp32Single, infoFp32Double;
    ASSERT_TRUE(ExecuteTiling(paraFp32Single, infoFp32Single));
    ASSERT_TRUE(ExecuteTiling(paraFp32Double, infoFp32Double));
    EXPECT_NE(infoFp32Single.tilingKey, infoFp32Double.tilingKey);

    // bf16: single vs double
    auto paraBf16Single = MakeSoftsignTilingPara({4, 128}, ge::DT_BF16);
    auto paraBf16Double = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);

    TilingInfo infoBf16Single, infoBf16Double;
    ASSERT_TRUE(ExecuteTiling(paraBf16Single, infoBf16Single));
    ASSERT_TRUE(ExecuteTiling(paraBf16Double, infoBf16Double));
    EXPECT_NE(infoBf16Single.tilingKey, infoBf16Double.tilingKey);
}

// ============================================================================
// Test 26: All 6 TilingKey combinations are unique
// Verifies that 3 dtypes x 2 buffer modes = 6 distinct TilingKey values
// ============================================================================
TEST_F(SoftsignTilingTest, all_six_tilingkey_combinations_unique)
{
    // Single buffer cases (totalNum=512 <= 1024)
    auto paraFp16S = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT16);
    auto paraFp32S = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT);
    auto paraBf16S = MakeSoftsignTilingPara({4, 128}, ge::DT_BF16);

    // Double buffer cases (totalNum=2048 > 1024)
    auto paraFp16D = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);
    auto paraFp32D = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);
    auto paraBf16D = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);

    TilingInfo infoFp16S, infoFp32S, infoBf16S, infoFp16D, infoFp32D, infoBf16D;
    ASSERT_TRUE(ExecuteTiling(paraFp16S, infoFp16S));
    ASSERT_TRUE(ExecuteTiling(paraFp32S, infoFp32S));
    ASSERT_TRUE(ExecuteTiling(paraBf16S, infoBf16S));
    ASSERT_TRUE(ExecuteTiling(paraFp16D, infoFp16D));
    ASSERT_TRUE(ExecuteTiling(paraFp32D, infoFp32D));
    ASSERT_TRUE(ExecuteTiling(paraBf16D, infoBf16D));

    // Collect all 6 keys into a set to verify uniqueness
    std::set<int64_t> keys = {
        infoFp16S.tilingKey, infoFp32S.tilingKey, infoBf16S.tilingKey,
        infoFp16D.tilingKey, infoFp32D.tilingKey, infoBf16D.tilingKey
    };
    EXPECT_EQ(keys.size(), 6u) << "Expected 6 unique TilingKey values for 3 dtypes x 2 buffer modes";
}

// ============================================================================
// Test 27: Cross-dtype bytesPerElement verification
// NOTE: After the fp16 Cast path migration, fp16 and bf16 share the SAME Cast layout:
//   - double buffer: 2*2*2 + 4*3 = 20 bytes/elem (both)
//   - single buffer: 2*2*1 + 4*3 = 16 bytes/elem (both)
// This test verifies that fp16 and bf16 now produce IDENTICAL ubFactor values
// because they use the same compute path (Cast -> float -> compute -> Cast back).
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_ubfactor_matches_fp16_cast_path)
{
    // Both bf16 and fp16 now share the Cast path.
    // Double buffer: bf16 = 20 bytes/elem, fp16 = 20 bytes/elem
    auto paraFp16 = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT16);  // double buffer
    auto paraBf16 = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);    // double buffer

    TilingInfo infoFp16, infoBf16;
    SoftsignTilingData dataFp16, dataBf16;
    ASSERT_TRUE(RunTilingAndGetData(paraFp16, infoFp16, dataFp16));
    ASSERT_TRUE(RunTilingAndGetData(paraBf16, infoBf16, dataBf16));

    // fp16 and bf16 must have identical ubFactor (same Cast path layout)
    EXPECT_EQ(dataFp16.ubFactor, dataBf16.ubFactor);

    // TilingKeys must still differ (different dtype means different template instantiation)
    EXPECT_NE(infoFp16.tilingKey, infoBf16.tilingKey);
}

// ============================================================================
// Test 28: bf16 single-buffer bytesPerElement equals fp16 single-buffer (16 bytes/elem)
// After the fp16 Cast path migration, fp16 also uses 3 float buffers, so both
// fp16 and bf16 single-buffer layouts are identical (16 bytes/elem).
// ============================================================================
TEST_F(SoftsignTilingTest, bf16_single_buffer_bytesPerElement_matches_fp16)
{
    auto paraFp16 = MakeSoftsignTilingPara({4, 128}, ge::DT_FLOAT16);  // single buffer
    auto paraBf16 = MakeSoftsignTilingPara({4, 128}, ge::DT_BF16);    // single buffer

    TilingInfo infoFp16, infoBf16;
    SoftsignTilingData dataFp16, dataBf16;
    ASSERT_TRUE(RunTilingAndGetData(paraFp16, infoFp16, dataFp16));
    ASSERT_TRUE(RunTilingAndGetData(paraBf16, infoBf16, dataBf16));

    // fp16 single: 16 bytes/elem, bf16 single: 16 bytes/elem
    // Both use the Cast path, so ubFactor must be identical.
    EXPECT_EQ(dataBf16.ubFactor, dataFp16.ubFactor);

    // TilingKey must still differ because dtype is part of the template instantiation
    EXPECT_NE(infoFp16.tilingKey, infoBf16.tilingKey);
}

// ============================================================================
// Test 29: fp32 and bf16 double-buffer bytesPerElement both equal 20
// but may have different ubFactor due to alignment differences
// ============================================================================
TEST_F(SoftsignTilingTest, fp32_bf16_double_buffer_same_bytes_per_element)
{
    auto paraFp32 = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);
    auto paraBf16 = MakeSoftsignTilingPara({8, 256}, ge::DT_BF16);

    TilingInfo infoFp32, infoBf16;
    SoftsignTilingData dataFp32, dataBf16;
    ASSERT_TRUE(RunTilingAndGetData(paraFp32, infoFp32, dataFp32));
    ASSERT_TRUE(RunTilingAndGetData(paraBf16, infoBf16, dataBf16));

    // Both have 20 bytes/elem in double-buffer mode
    // ubFactor = FloorAlign(196608 / 20, alignment)
    // The raw value before alignment is 9830 for both
    // They should have the same ubFactor (same bytesPerElement, same alignment)
    EXPECT_EQ(dataFp32.ubFactor, dataBf16.ubFactor);

    // But TilingKeys must differ
    EXPECT_NE(infoFp32.tilingKey, infoBf16.tilingKey);
}

// ============================================================================
// Test 30: Tiling consistency across different shapes with same totalNum and dtype
// Verifies that tiling result depends only on totalNum, not shape dimensions
// ============================================================================
TEST_F(SoftsignTilingTest, tiling_consistent_across_equivalent_shapes)
{
    // All shapes have totalNum = 2048, fp32
    auto para1d = MakeSoftsignTilingPara({2048}, ge::DT_FLOAT);
    auto para2d = MakeSoftsignTilingPara({8, 256}, ge::DT_FLOAT);
    auto para3d = MakeSoftsignTilingPara({4, 16, 32}, ge::DT_FLOAT);

    TilingInfo info1d, info2d, info3d;
    SoftsignTilingData data1d, data2d, data3d;
    ASSERT_TRUE(RunTilingAndGetData(para1d, info1d, data1d));
    ASSERT_TRUE(RunTilingAndGetData(para2d, info2d, data2d));
    ASSERT_TRUE(RunTilingAndGetData(para3d, info3d, data3d));

    // All should produce identical tiling results
    EXPECT_EQ(data1d.totalNum, data2d.totalNum);
    EXPECT_EQ(data2d.totalNum, data3d.totalNum);
    EXPECT_EQ(data1d.blockFactor, data2d.blockFactor);
    EXPECT_EQ(data2d.blockFactor, data3d.blockFactor);
    EXPECT_EQ(data1d.ubFactor, data2d.ubFactor);
    EXPECT_EQ(data2d.ubFactor, data3d.ubFactor);
    EXPECT_EQ(info1d.tilingKey, info2d.tilingKey);
    EXPECT_EQ(info2d.tilingKey, info3d.tilingKey);
}

// ============================================================================
// Iteration 3: Extreme Edge Cases and Full-Spec Coverage
// ============================================================================

// ============================================================================
// Test 31: Extreme large shape (stress test for ubFactor limit)
// Shape: {4096, 4096} -> totalNum = 16777216 (16M elements)
// Verifies that tiling handles very large shapes correctly
// ============================================================================
TEST_F(SoftsignTilingTest, extreme_large_shape_fp16)
{
    auto para = MakeSoftsignTilingPara({4096, 4096}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 4096 * 4096;  // 16777216
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT16, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    // All cores must be used for extreme large data
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
    // Each block must process way more than a single ubFactor (multiple UB iterations)
    EXPECT_GT(tilingData.blockFactor, tilingData.ubFactor);
}

// ============================================================================
// Test 32: Extreme large shape - fp32 variant
// Shape: {2048, 4096} -> totalNum = 8388608
// ============================================================================
TEST_F(SoftsignTilingTest, extreme_large_shape_fp32)
{
    auto para = MakeSoftsignTilingPara({2048, 4096}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 2048 * 4096;
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 33: Extreme large shape - bf16 variant
// Shape: {2048, 4096} -> totalNum = 8388608
// ============================================================================
TEST_F(SoftsignTilingTest, extreme_large_shape_bf16)
{
    auto para = MakeSoftsignTilingPara({2048, 4096}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 2048 * 4096;
    int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_BF16, true);

    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 34: Minimum shape - single element (totalNum = 1)
// Shape: {1} -> totalNum = 1
// Verifies single-core degradation with absolute minimum workload
// ============================================================================
TEST_F(SoftsignTilingTest, single_element_fp32)
{
    auto para = MakeSoftsignTilingPara({1}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 1);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // Only 1 core needed
    // Single element uses single-buffer (totalNum=1 <= 1024)
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT, false);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 35: Minimum shape - single element bf16
// ============================================================================
TEST_F(SoftsignTilingTest, single_element_bf16)
{
    auto para = MakeSoftsignTilingPara({1}, ge::DT_BF16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 1);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// ============================================================================
// Test 36: Uniform multi-core split - totalNum exactly divisible by coreNum
// Shape: {20, 100} -> totalNum = 2000 (coreNum=20, blockFactor=100)
// Verifies that all cores get exactly the same workload
// ============================================================================
TEST_F(SoftsignTilingTest, uniform_multi_core_split)
{
    // coreNum = 20, totalNum = 2000 -> blockFactor = 100, usedCoreNum = 20
    auto para = MakeSoftsignTilingPara({20, 100}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    int64_t totalNum = 20 * 100;  // 2000
    EXPECT_EQ(tilingData.totalNum, totalNum);
    EXPECT_EQ(tilingData.blockFactor, 100);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);  // all cores used
    // Verify: totalNum % coreNum == 0
    EXPECT_EQ(totalNum % (int64_t)ASCEND910B_CORE_NUM, 0);
    // Verify: blockFactor * usedCoreNum == totalNum (uniform split)
    EXPECT_EQ(tilingData.blockFactor * (int64_t)tilingInfo.blockNum, totalNum);
}

// ============================================================================
// Test 37: Just above coreNum - (coreNum + 1) elements
// Shape: {21} -> totalNum = 21 (coreNum=20)
// Verifies: blockFactor = CeilDiv(21, 20) = 2, usedCoreNum = CeilDiv(21, 2) = 11
// Last core handles only 1 element (21 - 10*2 = 1)
// ============================================================================
TEST_F(SoftsignTilingTest, just_above_core_num)
{
    auto para = MakeSoftsignTilingPara({21}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 21);
    // blockFactor = CeilDiv(21, 20) = 2
    EXPECT_EQ(tilingData.blockFactor, 2);
    // usedCoreNum = CeilDiv(21, 2) = 11
    EXPECT_EQ(tilingInfo.blockNum, 11u);
}

// ============================================================================
// Test 38: Prime-number total elements - irregular split
// Shape: {997} -> totalNum = 997 (prime)
// Verifies: blockFactor = CeilDiv(997, 20) = 50, usedCoreNum = CeilDiv(997, 50) = 20
// ============================================================================
TEST_F(SoftsignTilingTest, prime_number_total)
{
    auto para = MakeSoftsignTilingPara({997}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 997);
    int64_t expectedBlockFactor = CeilDiv(997, (int64_t)ASCEND910B_CORE_NUM);  // 50
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    int64_t expectedUsedCoreNum = CeilDiv(997, expectedBlockFactor);  // 20
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);
}

// ============================================================================
// Test 39: Prime-number total elements just above threshold - triggers double buffer
// Shape: {1031} -> totalNum = 1031 (prime, > 1024)
// ============================================================================
TEST_F(SoftsignTilingTest, prime_above_threshold_double_buffer)
{
    auto para = MakeSoftsignTilingPara({1031}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 1031);
    EXPECT_GT(tilingData.totalNum, DOUBLE_BUFFER_THRESHOLD);

    // Should use double buffer
    int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, ge::DT_FLOAT16, true);
    EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
}

// ============================================================================
// Test 40: Odd-shape 1D large - stress tail core processing
// Shape: {65537} -> totalNum = 65537 (2^16 + 1)
// blockFactor = CeilDiv(65537, 20) = 3277, usedCoreNum = CeilDiv(65537, 3277) = 20
// Last core processes: 65537 - 19*3277 = 65537 - 62263 = 3274 (less than blockFactor)
// ============================================================================
TEST_F(SoftsignTilingTest, odd_1d_large_tail_core)
{
    auto para = MakeSoftsignTilingPara({65537}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 65537);
    int64_t expectedBlockFactor = CeilDiv(65537, (int64_t)ASCEND910B_CORE_NUM);
    EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);
    int64_t expectedUsedCoreNum = CeilDiv(65537, expectedBlockFactor);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)expectedUsedCoreNum);

    // Tail core has smaller workload: verify non-uniform split
    int64_t tailWorkload = 65537 - (expectedUsedCoreNum - 1) * expectedBlockFactor;
    EXPECT_GT(tailWorkload, 0);
    EXPECT_LE(tailWorkload, expectedBlockFactor);
}

// ============================================================================
// Test 41: Exactly 2 elements - minimum multi-core edge
// Shape: {2} -> totalNum = 2
// blockFactor = CeilDiv(2, 20) = 1, usedCoreNum = CeilDiv(2, 1) = 2
// ============================================================================
TEST_F(SoftsignTilingTest, two_elements)
{
    auto para = MakeSoftsignTilingPara({2}, ge::DT_FLOAT16);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 2);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_EQ(tilingInfo.blockNum, 2u);  // Exactly 2 cores needed
}

// ============================================================================
// Test 42: Exactly at coreNum elements - every core gets 1 element
// Shape: {20} -> totalNum = 20 (== coreNum)
// blockFactor = CeilDiv(20, 20) = 1, usedCoreNum = 20
// ============================================================================
TEST_F(SoftsignTilingTest, exactly_core_num_elements)
{
    auto para = MakeSoftsignTilingPara({20}, ge::DT_FLOAT);
    TilingInfo tilingInfo;
    SoftsignTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalNum, 20);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_EQ(tilingInfo.blockNum, (size_t)ASCEND910B_CORE_NUM);
}

// ============================================================================
// Test 43: High-dimensional (6D) shape with full-dtype rotation
// Shape: {2, 3, 4, 5, 6, 7} -> totalNum = 5040 (> 1024 threshold)
// ============================================================================
TEST_F(SoftsignTilingTest, high_dim_shape_all_dtypes)
{
    const std::vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    for (auto dtype : dtypes) {
        auto para = MakeSoftsignTilingPara({2, 3, 4, 5, 6, 7}, dtype);
        TilingInfo tilingInfo;
        SoftsignTilingData tilingData;
        ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

        int64_t totalNum = 2 * 3 * 4 * 5 * 6 * 7;  // 5040
        EXPECT_EQ(tilingData.totalNum, totalNum);
        EXPECT_GT(totalNum, DOUBLE_BUFFER_THRESHOLD);  // confirms double buffer

        int64_t expectedBlockFactor = CeilDiv(totalNum, (int64_t)ASCEND910B_CORE_NUM);
        EXPECT_EQ(tilingData.blockFactor, expectedBlockFactor);

        int64_t expectedUbFactor = ComputeExpectedUbFactor(ASCEND910B_UB_SIZE, dtype, true);
        EXPECT_EQ(tilingData.ubFactor, expectedUbFactor);
    }
}

// ============================================================================
// Test 44: TilingKey consistency - same dtype + mode always produces same key
// Verifies stability across different shapes with same totalNum range
// ============================================================================
TEST_F(SoftsignTilingTest, tilingkey_stable_within_mode)
{
    // All these have totalNum > 1024 (double buffer) with fp16
    auto para1 = MakeSoftsignTilingPara({2048}, ge::DT_FLOAT16);  // 2048
    auto para2 = MakeSoftsignTilingPara({4, 1024}, ge::DT_FLOAT16);  // 4096
    auto para3 = MakeSoftsignTilingPara({8, 8, 256}, ge::DT_FLOAT16);  // 16384

    TilingInfo info1, info2, info3;
    ASSERT_TRUE(ExecuteTiling(para1, info1));
    ASSERT_TRUE(ExecuteTiling(para2, info2));
    ASSERT_TRUE(ExecuteTiling(para3, info3));

    // Same dtype + double buffer -> same TilingKey
    EXPECT_EQ(info1.tilingKey, info2.tilingKey);
    EXPECT_EQ(info2.tilingKey, info3.tilingKey);
}

// ============================================================================
// Test 45: TilingKey consistency - single buffer mode
// ============================================================================
TEST_F(SoftsignTilingTest, tilingkey_stable_single_buffer_mode)
{
    // All have totalNum <= 1024 (single buffer) with fp32
    auto para1 = MakeSoftsignTilingPara({100}, ge::DT_FLOAT);
    auto para2 = MakeSoftsignTilingPara({10, 50}, ge::DT_FLOAT);
    auto para3 = MakeSoftsignTilingPara({2, 5, 100}, ge::DT_FLOAT);

    TilingInfo info1, info2, info3;
    ASSERT_TRUE(ExecuteTiling(para1, info1));
    ASSERT_TRUE(ExecuteTiling(para2, info2));
    ASSERT_TRUE(ExecuteTiling(para3, info3));

    // Same dtype + single buffer -> same TilingKey
    EXPECT_EQ(info1.tilingKey, info2.tilingKey);
    EXPECT_EQ(info2.tilingKey, info3.tilingKey);
}

// ============================================================================
// Test 46: Empty tensor across all dtypes - regression guarantee
// ============================================================================
TEST_F(SoftsignTilingTest, empty_tensor_all_dtypes)
{
    const std::vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    for (auto dtype : dtypes) {
        auto para = MakeSoftsignTilingPara({0}, dtype);
        TilingInfo tilingInfo;
        SoftsignTilingData tilingData;
        ASSERT_TRUE(RunTilingAndGetData(para, tilingInfo, tilingData));

        EXPECT_EQ(tilingData.totalNum, 0);
        EXPECT_EQ(tilingData.blockFactor, 0);
        EXPECT_EQ(tilingData.ubFactor, 0);
        EXPECT_EQ(tilingInfo.blockNum, 1u);
        ASSERT_GE(tilingInfo.workspaceSizes.size(), 1u);
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
    }
}

// ============================================================================
// Test 47: Multi-empty-dim shape - {0, 10}, {5, 0, 3}
// Shapes with any dim == 0 result in totalNum == 0
// ============================================================================
TEST_F(SoftsignTilingTest, multi_empty_dim_shapes)
{
    // Shape {0, 10} -> totalNum = 0
    auto para1 = MakeSoftsignTilingPara({0, 10}, ge::DT_FLOAT16);
    TilingInfo info1;
    SoftsignTilingData data1;
    ASSERT_TRUE(RunTilingAndGetData(para1, info1, data1));
    EXPECT_EQ(data1.totalNum, 0);
    EXPECT_EQ(info1.blockNum, 1u);

    // Shape {5, 0, 3} -> totalNum = 0
    auto para2 = MakeSoftsignTilingPara({5, 0, 3}, ge::DT_FLOAT);
    TilingInfo info2;
    SoftsignTilingData data2;
    ASSERT_TRUE(RunTilingAndGetData(para2, info2, data2));
    EXPECT_EQ(data2.totalNum, 0);
    EXPECT_EQ(info2.blockNum, 1u);
}

// ============================================================================
// Test 48: Workspace is always 0 regardless of shape/dtype
// ============================================================================
TEST_F(SoftsignTilingTest, workspace_always_zero)
{
    const std::vector<std::pair<std::initializer_list<int64_t>, ge::DataType>> cases = {
        {{1}, ge::DT_FLOAT16},
        {{1024}, ge::DT_FLOAT16},
        {{8, 256}, ge::DT_FLOAT},
        {{4096, 4096}, ge::DT_BF16},
        {{0}, ge::DT_FLOAT16},
    };
    for (auto& [shape, dtype] : cases) {
        auto para = MakeSoftsignTilingPara(shape, dtype);
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
        ASSERT_GE(tilingInfo.workspaceSizes.size(), 1u);
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
    }
}

// ============================================================================
// Test 49: BlockFactor monotonic relation to totalNum (within same dtype)
// As totalNum grows from small to large, blockFactor should also grow
// ============================================================================
TEST_F(SoftsignTilingTest, block_factor_monotonic_with_total)
{
    auto paraSmall = MakeSoftsignTilingPara({40}, ge::DT_FLOAT16);     // blockFactor = CeilDiv(40,20) = 2
    auto paraMid = MakeSoftsignTilingPara({400}, ge::DT_FLOAT16);      // blockFactor = CeilDiv(400,20) = 20
    auto paraLarge = MakeSoftsignTilingPara({40000}, ge::DT_FLOAT16);  // blockFactor = CeilDiv(40000,20) = 2000

    TilingInfo infoS, infoM, infoL;
    SoftsignTilingData dataS, dataM, dataL;
    ASSERT_TRUE(RunTilingAndGetData(paraSmall, infoS, dataS));
    ASSERT_TRUE(RunTilingAndGetData(paraMid, infoM, dataM));
    ASSERT_TRUE(RunTilingAndGetData(paraLarge, infoL, dataL));

    EXPECT_LT(dataS.blockFactor, dataM.blockFactor);
    EXPECT_LT(dataM.blockFactor, dataL.blockFactor);
}

// ============================================================================
// Test 50: TilingData size sanity check - ensure the struct fits within max
// ============================================================================
TEST_F(SoftsignTilingTest, tiling_data_size_within_limit)
{
    // TilingData should be well under 4096 bytes
    EXPECT_LT(sizeof(SoftsignTilingData), TILING_DATA_MAX_SIZE);
    // Actual size should be small (totalNum, blockFactor, ubFactor = 3 x int64_t = 24 bytes)
    EXPECT_LE(sizeof(SoftsignTilingData), 128u);
}

}  // namespace SoftsignUT
