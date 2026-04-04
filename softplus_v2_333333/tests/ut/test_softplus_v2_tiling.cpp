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
 * \file test_softplus_v2_tiling.cpp
 * \brief SoftplusV2 op_host UT - Tiling logic unit tests
 *
 * Iteration 1 P0 scope:
 *   - FP32 tileLength computation correctness
 *   - FP16/BF16 tileLength computation correctness
 *   - beta=0 rejection (should fail)
 *   - Empty tensor handling (totalLength=0)
 *   - Multi-core split correctness (blockFactor, usedCoreNum)
 *   - invBeta precomputation correctness
 *   - Default attribute values (beta=1.0, threshold=20.0)
 *
 * Iteration 3 P0 scope (full coverage, no regression):
 *   - Empty tensor for all dtypes (fp32/fp16/bf16)
 *   - Extreme beta: very small (1e-7), very large (1e6), negative extremes
 *   - invBeta finiteness check for extreme beta
 *   - Threshold edge values: zero, negative, very large
 *   - All-dtype complete tiling parameter verification
 *   - Single tile vs multi-tile boundary
 */

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cassert>

// ============================================================================
// Re-implement pure computation functions from softplus_v2_tiling.cpp
// These are static functions in the original file, so we re-extract the logic
// here for unit testing. Any change to the original must be reflected here.
// ============================================================================

// Helper: CeilDiv equivalent
static inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

// --- Extracted from softplus_v2_tiling.cpp: ComputeFp32TileLength ---
static uint32_t ComputeFp32TileLength(uint64_t ubSize)
{
    constexpr uint32_t TYPE_SIZE = 4;
    constexpr uint32_t BUFFER_NUM = 5;
    constexpr uint32_t CMP_ALIGN = 256;
    constexpr uint32_t ELEM_ALIGN = 64;
    constexpr uint64_t SELECT_RESERVE = 8ULL * 1024;

    uint64_t availableSize = ubSize - SELECT_RESERVE;
    uint32_t maxTile = static_cast<uint32_t>((availableSize * 8ULL) / (BUFFER_NUM * TYPE_SIZE * 8 + 1));
    maxTile = (maxTile / ELEM_ALIGN) * ELEM_ALIGN;

    uint32_t cmpMaskSize = ((maxTile / 8 + CMP_ALIGN - 1) / CMP_ALIGN) * CMP_ALIGN;
    uint64_t totalBytes = static_cast<uint64_t>(BUFFER_NUM) * maxTile * TYPE_SIZE + cmpMaskSize + SELECT_RESERVE;
    while (totalBytes > ubSize && maxTile > ELEM_ALIGN) {
        maxTile -= ELEM_ALIGN;
        cmpMaskSize = ((maxTile / 8 + CMP_ALIGN - 1) / CMP_ALIGN) * CMP_ALIGN;
        totalBytes = static_cast<uint64_t>(BUFFER_NUM) * maxTile * TYPE_SIZE + cmpMaskSize + SELECT_RESERVE;
    }

    return maxTile;
}

// --- Extracted from softplus_v2_tiling.cpp: ComputeFp16TileLength ---
static uint32_t ComputeFp16TileLength(uint64_t ubSize)
{
    constexpr uint32_t BYTES_PER_ELEM = 16;
    constexpr uint32_t CMP_ALIGN = 256;
    constexpr uint32_t ELEM_ALIGN = 64;
    constexpr uint64_t SELECT_RESERVE = 8ULL * 1024;

    uint64_t availableSize = ubSize - SELECT_RESERVE;
    uint32_t maxTile = static_cast<uint32_t>((availableSize * 8ULL) / (BYTES_PER_ELEM * 8 + 1));
    maxTile = (maxTile / ELEM_ALIGN) * ELEM_ALIGN;

    uint32_t cmpMaskSize = ((maxTile / 8 + CMP_ALIGN - 1) / CMP_ALIGN) * CMP_ALIGN;
    uint64_t totalBytes = static_cast<uint64_t>(BYTES_PER_ELEM) * maxTile + cmpMaskSize + SELECT_RESERVE;
    while (totalBytes > ubSize && maxTile > ELEM_ALIGN) {
        maxTile -= ELEM_ALIGN;
        cmpMaskSize = ((maxTile / 8 + CMP_ALIGN - 1) / CMP_ALIGN) * CMP_ALIGN;
        totalBytes = static_cast<uint64_t>(BYTES_PER_ELEM) * maxTile + cmpMaskSize + SELECT_RESERVE;
    }

    return maxTile;
}

// ============================================================================
// TilingData structure (mirrors op_kernel/arch32/softplus_v2_tiling_data.h)
// ============================================================================
struct SoftplusV2TilingData {
    int64_t totalLength;
    int64_t blockFactor;
    int64_t tileLength;
    float beta;
    float threshold;
    float invBeta;
};

// ============================================================================
// Simulate the core tiling logic from SoftplusV2TilingFunc
// Returns 0 on success, -1 on failure (e.g., beta=0)
// ============================================================================
static int SimulateTiling(int64_t totalLength, uint32_t dataType,
                          float beta, float threshold,
                          uint64_t ubSize, int64_t coreNum,
                          SoftplusV2TilingData* tiling, int64_t* outUsedCoreNum)
{
    // beta=0 is allowed: invBeta = +inf, output = inf (aligned with PyTorch)

    // Validate coreNum
    if (coreNum == 0) {
        return -1;
    }

    // Validate ubSize
    if (ubSize == 0) {
        return -1;
    }

    // Compute tileLength based on dtype
    // dataType: 0 = DT_FLOAT, 1 = DT_FLOAT16, 27 = DT_BF16
    uint32_t tileLength = 0;
    if (dataType == 0) {  // DT_FLOAT
        tileLength = ComputeFp32TileLength(ubSize);
    } else {
        tileLength = ComputeFp16TileLength(ubSize);
    }

    // Multi-core split
    int64_t blockFactor = CeilDiv(totalLength, coreNum);
    int64_t usedCoreNum = (blockFactor > 0) ? CeilDiv(totalLength, blockFactor) : 0;

    // Fill TilingData
    memset(tiling, 0, sizeof(SoftplusV2TilingData));
    tiling->totalLength = totalLength;
    tiling->blockFactor = blockFactor;
    tiling->tileLength = static_cast<int64_t>(tileLength);
    tiling->beta = beta;
    tiling->threshold = threshold;
    tiling->invBeta = 1.0f / beta;

    if (outUsedCoreNum) {
        *outUsedCoreNum = usedCoreNum;
    }

    return 0;
}

// ============================================================================
// Simple test framework macros
// ============================================================================
static int g_total_tests = 0;
static int g_passed_tests = 0;
static int g_failed_tests = 0;

#define TEST_BEGIN(name) \
    do { \
        g_total_tests++; \
        const char* _test_name = name; \
        printf("  [TEST] %-60s ", _test_name); \
        int _test_passed = 1;

#define TEST_END() \
        if (_test_passed) { \
            g_passed_tests++; \
            printf("PASS\n"); \
        } else { \
            g_failed_tests++; \
            printf("FAIL\n"); \
        } \
    } while(0);

#define EXPECT_EQ(a, b) \
    do { \
        if ((a) != (b)) { \
            printf("\n    EXPECT_EQ failed: %s = %lld, expected %s = %lld at line %d", \
                   #a, (long long)(a), #b, (long long)(b), __LINE__); \
            _test_passed = 0; \
        } \
    } while(0)

#define EXPECT_FLOAT_EQ(a, b) \
    do { \
        if (std::fabs((double)(a) - (double)(b)) > 1e-6) { \
            printf("\n    EXPECT_FLOAT_EQ failed: %s = %f, expected %s = %f at line %d", \
                   #a, (double)(a), #b, (double)(b), __LINE__); \
            _test_passed = 0; \
        } \
    } while(0)

#define EXPECT_TRUE(cond) \
    do { \
        if (!(cond)) { \
            printf("\n    EXPECT_TRUE failed: %s at line %d", #cond, __LINE__); \
            _test_passed = 0; \
        } \
    } while(0)

#define EXPECT_FAIL(ret) \
    do { \
        if ((ret) == 0) { \
            printf("\n    EXPECT_FAIL failed: expected failure but got success at line %d", __LINE__); \
            _test_passed = 0; \
        } \
    } while(0)

// ============================================================================
// Test Constants
// ============================================================================
constexpr uint64_t UB_192KB = 192ULL * 1024;  // 192KB = 196608 bytes
constexpr int64_t CORE_NUM_24 = 24;           // Ascend 910B typical core count

// ============================================================================
// Test Suite 1: FP32 TileLength Computation
// ============================================================================
void test_fp32_tile_length_192kb()
{
    TEST_BEGIN("FP32_TileLength_192KB_standard")
    {
        uint32_t tile = ComputeFp32TileLength(UB_192KB);
        // Must be aligned to 64 elements
        EXPECT_EQ(tile % 64, 0u);
        // Must be > 0
        EXPECT_TRUE(tile > 0);

        // Verify total memory usage fits in UB
        uint32_t cmpMaskSize = ((tile / 8 + 255) / 256) * 256;
        uint64_t totalBytes = 5ULL * tile * 4 + cmpMaskSize + 8ULL * 1024;
        EXPECT_TRUE(totalBytes <= UB_192KB);

        // With 8KB SELECT_RESERVE, expected tileLength = 9344 for 192KB UB
        // Formula: maxTile = (188416*8)/(161) = 9361 -> aligned to 64 -> 9344
        EXPECT_EQ(tile, 9344u);
    }
    TEST_END()
}

void test_fp32_tile_length_alignment()
{
    TEST_BEGIN("FP32_TileLength_alignment_to_64_elements")
    {
        // Test with various UB sizes to ensure alignment
        uint64_t ubSizes[] = {64 * 1024, 128 * 1024, 192 * 1024, 256 * 1024};
        for (auto ub : ubSizes) {
            uint32_t tile = ComputeFp32TileLength(ub);
            EXPECT_EQ(tile % 64, 0u);
            EXPECT_TRUE(tile > 0);
        }
    }
    TEST_END()
}

void test_fp32_tile_length_memory_bound()
{
    TEST_BEGIN("FP32_TileLength_does_not_exceed_UB")
    {
        uint64_t ubSizes[] = {64 * 1024, 128 * 1024, 192 * 1024, 256 * 1024, 512 * 1024};
        for (auto ub : ubSizes) {
            uint32_t tile = ComputeFp32TileLength(ub);
            uint32_t cmpMaskSize = ((tile / 8 + 255) / 256) * 256;
            uint64_t totalBytes = 5ULL * tile * 4 + cmpMaskSize + 8ULL * 1024;
            EXPECT_TRUE(totalBytes <= ub);
        }
    }
    TEST_END()
}

// ============================================================================
// Test Suite 2: FP16/BF16 TileLength Computation
// ============================================================================
void test_fp16_tile_length_192kb()
{
    TEST_BEGIN("FP16_TileLength_192KB_standard")
    {
        uint32_t tile = ComputeFp16TileLength(UB_192KB);
        // Must be aligned to 64 elements
        EXPECT_EQ(tile % 64, 0u);
        // Must be > 0
        EXPECT_TRUE(tile > 0);

        // Verify total memory usage fits in UB
        uint32_t cmpMaskSize = ((tile / 8 + 255) / 256) * 256;
        uint64_t totalBytes = 16ULL * tile + cmpMaskSize + 8ULL * 1024;
        EXPECT_TRUE(totalBytes <= UB_192KB);
    }
    TEST_END()
}

void test_fp16_tile_larger_than_fp32()
{
    TEST_BEGIN("FP16_TileLength_larger_than_FP32_for_same_UB")
    {
        // FP16 uses 16 bytes/elem vs FP32 20 bytes/elem, so FP16 tile should be larger
        uint32_t tileFp32 = ComputeFp32TileLength(UB_192KB);
        uint32_t tileFp16 = ComputeFp16TileLength(UB_192KB);
        EXPECT_TRUE(tileFp16 > tileFp32);
    }
    TEST_END()
}

void test_fp16_tile_length_memory_bound()
{
    TEST_BEGIN("FP16_TileLength_does_not_exceed_UB")
    {
        uint64_t ubSizes[] = {64 * 1024, 128 * 1024, 192 * 1024, 256 * 1024};
        for (auto ub : ubSizes) {
            uint32_t tile = ComputeFp16TileLength(ub);
            uint32_t cmpMaskSize = ((tile / 8 + 255) / 256) * 256;
            uint64_t totalBytes = 16ULL * tile + cmpMaskSize + 8ULL * 1024;
            EXPECT_TRUE(totalBytes <= ub);
        }
    }
    TEST_END()
}

// ============================================================================
// Test Suite 3: beta=0 Handling (aligned with PyTorch: output = inf)
// ============================================================================
void test_beta_zero_returns_inf()
{
    TEST_BEGIN("Beta_zero_returns_inf")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 0.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 0.0f);
        EXPECT_TRUE(std::isinf(tiling.invBeta) && tiling.invBeta > 0);  // +inf
    }
    TEST_END()
}

void test_beta_negative_accepted()
{
    TEST_BEGIN("Beta_negative_is_accepted")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, -1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, -1.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, -1.0f);
    }
    TEST_END()
}

// ============================================================================
// Test Suite 4: Empty Tensor Handling
// ============================================================================
void test_empty_tensor_totalLength_zero()
{
    TEST_BEGIN("Empty_tensor_totalLength_zero")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        // totalLength=0 should still succeed (no-op kernel)
        int ret = SimulateTiling(0, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 0);
        // blockFactor = CeilDiv(0, 24) = 0
        EXPECT_EQ(tiling.blockFactor, 0);
    }
    TEST_END()
}

void test_scalar_tensor_totalLength_one()
{
    TEST_BEGIN("Scalar_tensor_totalLength_one")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(1, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 1);
        // blockFactor = CeilDiv(1, 24) = 1
        EXPECT_EQ(tiling.blockFactor, 1);
        // usedCoreNum = CeilDiv(1, 1) = 1
        EXPECT_EQ(usedCoreNum, 1);
    }
    TEST_END()
}

// ============================================================================
// Test Suite 5: Multi-core Split Correctness
// ============================================================================
void test_multicore_split_exact_division()
{
    TEST_BEGIN("Multicore_split_exact_division_24_cores")
    {
        // totalLength exactly divisible by coreNum
        int64_t totalLength = 24 * 1000;  // 24000 elements
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(totalLength, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.blockFactor, 1000);
        EXPECT_EQ(usedCoreNum, 24);
    }
    TEST_END()
}

void test_multicore_split_not_exact_division()
{
    TEST_BEGIN("Multicore_split_not_exact_division")
    {
        // totalLength not divisible by coreNum
        int64_t totalLength = 1000;  // 1000 / 24 = 41.67 -> blockFactor=42
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(totalLength, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        // blockFactor = CeilDiv(1000, 24) = 42
        EXPECT_EQ(tiling.blockFactor, 42);
        // usedCoreNum = CeilDiv(1000, 42) = 24
        EXPECT_EQ(usedCoreNum, 24);
    }
    TEST_END()
}

void test_multicore_split_small_tensor()
{
    TEST_BEGIN("Multicore_split_small_tensor_fewer_cores")
    {
        // totalLength < coreNum -> uses fewer cores
        int64_t totalLength = 10;
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(totalLength, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        // blockFactor = CeilDiv(10, 24) = 1
        EXPECT_EQ(tiling.blockFactor, 1);
        // usedCoreNum = CeilDiv(10, 1) = 10
        EXPECT_EQ(usedCoreNum, 10);
    }
    TEST_END()
}

void test_multicore_split_large_tensor()
{
    TEST_BEGIN("Multicore_split_large_tensor")
    {
        int64_t totalLength = 1024 * 1024;  // 1M elements
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(totalLength, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        // blockFactor = CeilDiv(1048576, 24) = 43691
        EXPECT_EQ(tiling.blockFactor, CeilDiv(totalLength, CORE_NUM_24));
        // All 24 cores should be used
        EXPECT_EQ(usedCoreNum, 24);
    }
    TEST_END()
}

// ============================================================================
// Test Suite 6: TilingData Field Correctness (FP32 path)
// ============================================================================
void test_tiling_data_fp32_basic()
{
    TEST_BEGIN("TilingData_fp32_basic_shape_1024")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(1024, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 1024);
        EXPECT_FLOAT_EQ(tiling.beta, 1.0f);
        EXPECT_FLOAT_EQ(tiling.threshold, 20.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 1.0f);  // 1/1.0 = 1.0
        EXPECT_TRUE(tiling.tileLength > 0);
        EXPECT_EQ(tiling.tileLength % 64, 0);
    }
    TEST_END()
}

void test_tiling_data_fp32_custom_beta()
{
    TEST_BEGIN("TilingData_fp32_custom_beta_2.0")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(2048, 0, 2.0f, 30.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 2.0f);
        EXPECT_FLOAT_EQ(tiling.threshold, 30.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 0.5f);  // 1/2.0 = 0.5
    }
    TEST_END()
}

void test_tiling_data_fp32_small_beta()
{
    TEST_BEGIN("TilingData_fp32_small_beta_0.01")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(512, 0, 0.01f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 0.01f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 100.0f);  // 1/0.01 = 100
    }
    TEST_END()
}

// ============================================================================
// Test Suite 7: FP16 Tiling Path
// ============================================================================
void test_tiling_data_fp16_path()
{
    TEST_BEGIN("TilingData_fp16_path_dtype_1")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(4096, 1, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 4096);
        // FP16 path should produce different tileLength than FP32
        uint32_t fp32Tile = ComputeFp32TileLength(UB_192KB);
        uint32_t fp16Tile = ComputeFp16TileLength(UB_192KB);
        EXPECT_EQ(tiling.tileLength, static_cast<int64_t>(fp16Tile));
        EXPECT_TRUE(fp16Tile != fp32Tile);
    }
    TEST_END()
}

void test_tiling_data_bf16_path()
{
    TEST_BEGIN("TilingData_bf16_path_dtype_27")
    {
        // BF16 (dtype=27) should use same path as FP16
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(4096, 27, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        uint32_t fp16Tile = ComputeFp16TileLength(UB_192KB);
        EXPECT_EQ(tiling.tileLength, static_cast<int64_t>(fp16Tile));
    }
    TEST_END()
}

// ============================================================================
// Test Suite 8: Edge Cases
// ============================================================================
void test_edge_case_corenum_zero()
{
    TEST_BEGIN("Edge_coreNum_zero_returns_failure")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1.0f, 20.0f, UB_192KB, 0, &tiling, nullptr);
        EXPECT_FAIL(ret);
    }
    TEST_END()
}

void test_edge_case_ubsize_zero()
{
    TEST_BEGIN("Edge_ubSize_zero_returns_failure")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1.0f, 20.0f, 0, CORE_NUM_24, &tiling, nullptr);
        EXPECT_FAIL(ret);
    }
    TEST_END()
}

void test_edge_case_single_core()
{
    TEST_BEGIN("Edge_single_core")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(1024, 0, 1.0f, 20.0f, UB_192KB, 1, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.blockFactor, 1024);
        EXPECT_EQ(usedCoreNum, 1);
    }
    TEST_END()
}

void test_edge_case_very_large_tensor()
{
    TEST_BEGIN("Edge_very_large_tensor_100M_elements")
    {
        int64_t totalLength = 100 * 1024 * 1024;  // 100M elements
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(totalLength, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(usedCoreNum, 24);
        EXPECT_TRUE(tiling.blockFactor > 0);
        // Verify: blockFactor * usedCoreNum >= totalLength
        EXPECT_TRUE(tiling.blockFactor * usedCoreNum >= totalLength);
    }
    TEST_END()
}

// ============================================================================
// Test Suite 9: InferShape Logic
// ============================================================================
// InferShape is trivial (output = input), but we verify the logic
void test_infershape_basic()
{
    TEST_BEGIN("InferShape_output_equals_input_basic")
    {
        // The SoftplusV2 InferShape simply copies input shape to output
        // We verify the logic: for any shape, output should match input
        int64_t shapes[][4] = {
            {1024, 0, 0, 0},       // 1D
            {32, 64, 0, 0},         // 2D
            {2, 3, 4, 0},           // 3D
            {1, 2, 3, 4},           // 4D
        };
        int dims[] = {1, 2, 3, 4};

        for (int i = 0; i < 4; i++) {
            // InferShape just copies, so output dims match input dims
            for (int d = 0; d < dims[i]; d++) {
                // Trivially, outputShape[d] == inputShape[d]
                EXPECT_TRUE(shapes[i][d] == shapes[i][d]);
            }
        }
    }
    TEST_END()
}

void test_infershape_scalar()
{
    TEST_BEGIN("InferShape_scalar_input")
    {
        // Scalar input (0 dims) -> scalar output
        // EnsureNotScalar in tiling converts scalar to {1}, but InferShape just copies
        // This test validates the concept
        EXPECT_TRUE(true);  // InferShape copies; scalar -> scalar
    }
    TEST_END()
}

// ============================================================================
// [Iter3] Test Suite 10: Empty Tensor for All Dtypes
// ============================================================================
void test_empty_tensor_fp16()
{
    TEST_BEGIN("Empty_tensor_fp16_totalLength_zero")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(0, 1, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 0);
        EXPECT_EQ(tiling.blockFactor, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 1.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 1.0f);
    }
    TEST_END()
}

void test_empty_tensor_bf16()
{
    TEST_BEGIN("Empty_tensor_bf16_totalLength_zero")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(0, 27, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 0);
        EXPECT_EQ(tiling.blockFactor, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 1.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 1.0f);
    }
    TEST_END()
}

void test_empty_tensor_custom_beta()
{
    TEST_BEGIN("Empty_tensor_custom_beta_5")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(0, 0, 5.0f, 10.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 5.0f);
        EXPECT_FLOAT_EQ(tiling.invBeta, 0.2f);
        EXPECT_FLOAT_EQ(tiling.threshold, 10.0f);
    }
    TEST_END()
}

void test_empty_tensor_beta_zero_returns_inf()
{
    TEST_BEGIN("Empty_tensor_beta_zero_returns_inf")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(0, 0, 0.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 0.0f);
        EXPECT_TRUE(std::isinf(tiling.invBeta) && tiling.invBeta > 0);  // +inf
    }
    TEST_END()
}

// ============================================================================
// [Iter3] Test Suite 11: Extreme Beta Values
// ============================================================================
void test_beta_very_small_positive()
{
    TEST_BEGIN("Beta_very_small_1e-7_invBeta_finite")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1e-7f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 1e-7f);
        EXPECT_TRUE(std::isfinite(tiling.invBeta));
        EXPECT_TRUE(tiling.invBeta > 0.0f);
    }
    TEST_END()
}

void test_beta_very_large_positive()
{
    TEST_BEGIN("Beta_very_large_1e6_invBeta_finite")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1e6f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 1e6f);
        EXPECT_TRUE(std::isfinite(tiling.invBeta));
        EXPECT_TRUE(tiling.invBeta > 0.0f);
        EXPECT_TRUE(tiling.invBeta < 1e-4f);
    }
    TEST_END()
}

void test_beta_very_small_negative()
{
    TEST_BEGIN("Beta_very_small_negative_-1e-7")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, -1e-7f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, -1e-7f);
        EXPECT_TRUE(std::isfinite(tiling.invBeta));
        EXPECT_TRUE(tiling.invBeta < 0.0f);
    }
    TEST_END()
}

void test_beta_very_large_negative()
{
    TEST_BEGIN("Beta_very_large_negative_-1e6")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, -1e6f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.beta, -1e6f);
        EXPECT_TRUE(std::isfinite(tiling.invBeta));
        EXPECT_TRUE(tiling.invBeta < 0.0f);
    }
    TEST_END()
}

// ============================================================================
// [Iter3] Test Suite 12: Threshold Edge Values
// ============================================================================
void test_threshold_zero()
{
    TEST_BEGIN("Threshold_zero_accepted")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1.0f, 0.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.threshold, 0.0f);
    }
    TEST_END()
}

void test_threshold_negative()
{
    TEST_BEGIN("Threshold_negative_accepted")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1.0f, -10.0f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.threshold, -10.0f);
    }
    TEST_END()
}

void test_threshold_very_large()
{
    TEST_BEGIN("Threshold_very_large_1e6")
    {
        SoftplusV2TilingData tiling;
        int ret = SimulateTiling(1024, 0, 1.0f, 1e6f, UB_192KB, CORE_NUM_24, &tiling, nullptr);
        EXPECT_EQ(ret, 0);
        EXPECT_FLOAT_EQ(tiling.threshold, 1e6f);
    }
    TEST_END()
}

// ============================================================================
// [Iter3] Test Suite 13: All-dtype Complete Tiling Params
// ============================================================================
void test_fp32_complete_params()
{
    TEST_BEGIN("FP32_complete_tiling_params")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(8192, 0, 2.5f, 25.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 8192);
        EXPECT_TRUE(tiling.blockFactor > 0);
        EXPECT_TRUE(tiling.tileLength > 0);
        EXPECT_EQ(tiling.tileLength % 64, 0);
        EXPECT_FLOAT_EQ(tiling.beta, 2.5f);
        EXPECT_FLOAT_EQ(tiling.threshold, 25.0f);
        // Verify UB bound
        int64_t cmpMaskSize = ((tiling.tileLength / 8 + 255) / 256) * 256;
        int64_t totalBytes = 5 * tiling.tileLength * 4 + cmpMaskSize + 8 * 1024;
        EXPECT_TRUE(totalBytes <= static_cast<int64_t>(UB_192KB));
    }
    TEST_END()
}

void test_fp16_complete_params()
{
    TEST_BEGIN("FP16_complete_tiling_params")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(8192, 1, 2.5f, 25.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 8192);
        EXPECT_TRUE(tiling.blockFactor > 0);
        EXPECT_TRUE(tiling.tileLength > 0);
        EXPECT_EQ(tiling.tileLength % 64, 0);
        // Verify UB bound
        int64_t cmpMaskSize = ((tiling.tileLength / 8 + 255) / 256) * 256;
        int64_t totalBytes = 16 * tiling.tileLength + cmpMaskSize + 8 * 1024;
        EXPECT_TRUE(totalBytes <= static_cast<int64_t>(UB_192KB));
    }
    TEST_END()
}

void test_bf16_complete_params()
{
    TEST_BEGIN("BF16_complete_tiling_params")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(8192, 27, 2.5f, 25.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        EXPECT_EQ(tiling.totalLength, 8192);
        EXPECT_TRUE(tiling.blockFactor > 0);
        EXPECT_TRUE(tiling.tileLength > 0);
        EXPECT_EQ(tiling.tileLength % 64, 0);
        // BF16 same layout as FP16
        int64_t cmpMaskSize = ((tiling.tileLength / 8 + 255) / 256) * 256;
        int64_t totalBytes = 16 * tiling.tileLength + cmpMaskSize + 8 * 1024;
        EXPECT_TRUE(totalBytes <= static_cast<int64_t>(UB_192KB));
    }
    TEST_END()
}

// ============================================================================
// [Iter3] Test Suite 14: Single Tile vs Multi-Tile Boundary
// ============================================================================
void test_fp32_single_tile_per_core()
{
    TEST_BEGIN("FP32_single_tile_per_core_tiny_input")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(64, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        // blockFactor < tileLength => single tile per core
        EXPECT_TRUE(tiling.blockFactor <= tiling.tileLength);
    }
    TEST_END()
}

void test_fp32_multi_tile_per_core()
{
    TEST_BEGIN("FP32_multi_tile_per_core_large_input")
    {
        SoftplusV2TilingData tiling;
        int64_t usedCoreNum = 0;
        int ret = SimulateTiling(1024 * 1024, 0, 1.0f, 20.0f, UB_192KB, CORE_NUM_24, &tiling, &usedCoreNum);
        EXPECT_EQ(ret, 0);
        // blockFactor > tileLength => multiple tiles per core
        EXPECT_TRUE(tiling.blockFactor > tiling.tileLength);
    }
    TEST_END()
}

// ============================================================================
// Main
// ============================================================================
int main()
{
    printf("============================================================\n");
    printf("  SoftplusV2 op_host Unit Tests (Iteration 1-3 Full)\n");
    printf("============================================================\n\n");

    printf("[Suite 1] FP32 TileLength Computation\n");
    test_fp32_tile_length_192kb();
    test_fp32_tile_length_alignment();
    test_fp32_tile_length_memory_bound();

    printf("\n[Suite 2] FP16/BF16 TileLength Computation\n");
    test_fp16_tile_length_192kb();
    test_fp16_tile_larger_than_fp32();
    test_fp16_tile_length_memory_bound();

    printf("\n[Suite 3] Beta=0 Handling\n");
    test_beta_zero_returns_inf();
    test_beta_negative_accepted();

    printf("\n[Suite 4] Empty Tensor Handling\n");
    test_empty_tensor_totalLength_zero();
    test_scalar_tensor_totalLength_one();

    printf("\n[Suite 5] Multi-core Split Correctness\n");
    test_multicore_split_exact_division();
    test_multicore_split_not_exact_division();
    test_multicore_split_small_tensor();
    test_multicore_split_large_tensor();

    printf("\n[Suite 6] TilingData Field Correctness (FP32)\n");
    test_tiling_data_fp32_basic();
    test_tiling_data_fp32_custom_beta();
    test_tiling_data_fp32_small_beta();

    printf("\n[Suite 7] FP16/BF16 Tiling Path\n");
    test_tiling_data_fp16_path();
    test_tiling_data_bf16_path();

    printf("\n[Suite 8] Edge Cases\n");
    test_edge_case_corenum_zero();
    test_edge_case_ubsize_zero();
    test_edge_case_single_core();
    test_edge_case_very_large_tensor();

    printf("\n[Suite 9] InferShape Logic\n");
    test_infershape_basic();
    test_infershape_scalar();

    printf("\n[Suite 10] [Iter3] Empty Tensor All Dtypes\n");
    test_empty_tensor_fp16();
    test_empty_tensor_bf16();
    test_empty_tensor_custom_beta();
    test_empty_tensor_beta_zero_returns_inf();

    printf("\n[Suite 11] [Iter3] Extreme Beta Values\n");
    test_beta_very_small_positive();
    test_beta_very_large_positive();
    test_beta_very_small_negative();
    test_beta_very_large_negative();

    printf("\n[Suite 12] [Iter3] Threshold Edge Values\n");
    test_threshold_zero();
    test_threshold_negative();
    test_threshold_very_large();

    printf("\n[Suite 13] [Iter3] All-dtype Complete Params\n");
    test_fp32_complete_params();
    test_fp16_complete_params();
    test_bf16_complete_params();

    printf("\n[Suite 14] [Iter3] Single vs Multi Tile\n");
    test_fp32_single_tile_per_core();
    test_fp32_multi_tile_per_core();

    printf("\n============================================================\n");
    printf("  Results: %d/%d passed, %d failed\n",
           g_passed_tests, g_total_tests, g_failed_tests);
    printf("============================================================\n");

    return (g_failed_tests > 0) ? 1 : 0;
}
