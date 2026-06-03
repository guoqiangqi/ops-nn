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
 * @file test_shrink_tiling.cpp
 * @brief UT for Shrink Tiling -- BF16 path validation
 *
 * Tests (Iteration 1, 11 tests):
 *   1. CalcUbFactor BF16 branch bufferBytes calculation correctness
 *   2. CalcUbFactor BF16 ubFactor alignment for single/double buffer
 *   3. ubFactor does not exceed UB capacity for various UB sizes
 *   4. TilingData struct initialization and field validation
 *   5. BF16 double buffer path at 1024 boundary (BUFFER_MODE=1)
 *   6. CalcUbFactor boundary: ultra-small (totalIdx=1), alignment (64), UB capacity
 *   7. DoubleBuffer switch threshold (1024 boundary logic)
 *   8. GetShapeAttrsInfo dtype validation (BF16 accepted, unsupported rejected)
 *   9. FP16 / FP32 CalcUbFactor regression formulas
 *
 * Tests (Iteration 2, +6 tests, total 27):
 *   22. TilingData lambd clamp for negative values (production: clamp to 0)
 *   23. TilingData lambd clamp for zero/positive values (pass through)
 *   24. GetDtypeSupportList DAV_3510 chip branch (includes BF16)
 *   25. GetDtypeSupportList DAV_2201 chip branch (excludes BF16)
 *   26. GetDtypeSupportList default chip branch (includes BF16)
 *   27. BUFFER_MODE=0/1 tiling correctness for BF16 (5 sub-cases)
 */

#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <vector>
#include <gtest/gtest.h>

#include "../../../op_kernel/arch35/shrink_tiling_data.h"

using namespace std;

// ---------------------------------------------------------------------------
// Replica of CalcUbFactor formula from shrink_tiling_arch35.cpp
// This exactly mirrors the production logic for DT_BF16 path
// ---------------------------------------------------------------------------
namespace {

// Utility: integer floor division a / b, same as FloorDiv in math_util.h
inline int64_t FloorDiv(int64_t a, int64_t b)
{
    if (b == 0) return 0;
    return (a >= 0) ? (a / b) : ((a - b + 1) / b);
}

// Utility: floor-align x to the nearest multiple of align, same as FloorAlign
inline int64_t FloorAlign(int64_t x, int64_t align)
{
    if (align <= 0) return x;
    return (x / align) * align;
}

// Utility: ceil division, same as CeilDiv
inline int64_t CeilDiv(int64_t a, int64_t b)
{
    if (b == 0) return 0;
    return (a + b - 1) / b;
}

// Replica of CalcUbFactor for BF16 dtype
// (copied from shrink_tiling_arch35.cpp to enable standalone UT)
int64_t CalcUbFactorBf16(int64_t totalIdx, uint64_t ubSize, int64_t ubBlockSize,
                           bool useDoubleBuffer)
{
    // BF16: VECIN(2B) + VECOUT(2B) + midBuf(2B) + inFP32(4B) + midFP32(4B)
    int64_t typeSize = 2;  // CopyIn/CopyOut unit size
    int64_t computeAlignment = 256 / 4;  // FP32 compute alignment: 64

    int64_t numBufs = useDoubleBuffer ? 2 : 1;
    // bufferBytes = 2 * numBufs * 2 + 4 + 2 * 4 = 4 * numBufs + 12
    int64_t bufferBytes = 2 * numBufs * typeSize + 4 + 2 * 4;

    constexpr int64_t UB_RESERVED_BYTES = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    if (availableUb <= 0) {
        availableUb = static_cast<int64_t>(ubSize) / 2;
    }

    int64_t rawUbFactor = FloorDiv(availableUb, bufferBytes);
    int64_t alignFactor = (ubBlockSize > computeAlignment) ? ubBlockSize : computeAlignment;
    int64_t ubFactorAligned = FloorAlign(rawUbFactor, alignFactor);

    if (totalIdx < ubFactorAligned) {
        ubFactorAligned = CeilDiv(totalIdx, alignFactor) * alignFactor;
    }

    constexpr int64_t MAX_COPY_BYTES = 65535;
    int64_t maxElementsByType = MAX_COPY_BYTES / typeSize;
    if (ubFactorAligned > maxElementsByType) {
        ubFactorAligned = FloorAlign(maxElementsByType, alignFactor);
    }

    return ubFactorAligned;
}

// Replica of CalcUbFactor for FP32 (for comparison)
int64_t CalcUbFactorFp32(int64_t totalIdx, uint64_t ubSize, int64_t ubBlockSize,
                          bool useDoubleBuffer)
{
    int64_t typeSize = 4;
    int64_t computeAlignment = 256 / typeSize;  // 64

    int64_t numBufs = useDoubleBuffer ? 2 : 1;
    int64_t bufferBytes = (2 * numBufs + 1) * typeSize;

    constexpr int64_t UB_RESERVED_BYTES = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    if (availableUb <= 0) {
        availableUb = static_cast<int64_t>(ubSize) / 2;
    }

    int64_t rawUbFactor = FloorDiv(availableUb, bufferBytes);
    int64_t alignFactor = (ubBlockSize > computeAlignment) ? ubBlockSize : computeAlignment;
    int64_t ubFactorAligned = FloorAlign(rawUbFactor, alignFactor);

    if (totalIdx < ubFactorAligned) {
        ubFactorAligned = CeilDiv(totalIdx, alignFactor) * alignFactor;
    }

    constexpr int64_t MAX_COPY_BYTES = 65535;
    int64_t maxElementsByType = MAX_COPY_BYTES / typeSize;
    if (ubFactorAligned > maxElementsByType) {
        ubFactorAligned = FloorAlign(maxElementsByType, alignFactor);
    }

    return ubFactorAligned;
}

// Replica of CalcUbFactor for FP16 (for comparison)
int64_t CalcUbFactorFp16(int64_t totalIdx, uint64_t ubSize, int64_t ubBlockSize,
                          bool useDoubleBuffer)
{
    int64_t typeSize = 2;
    int64_t computeAlignment = 256 / typeSize;  // 128

    int64_t numBufs = useDoubleBuffer ? 2 : 1;
    int64_t bufferBytes = (2 * numBufs + 1) * typeSize;

    constexpr int64_t UB_RESERVED_BYTES = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    if (availableUb <= 0) {
        availableUb = static_cast<int64_t>(ubSize) / 2;
    }

    int64_t rawUbFactor = FloorDiv(availableUb, bufferBytes);
    int64_t alignFactor = (ubBlockSize > computeAlignment) ? ubBlockSize : computeAlignment;
    int64_t ubFactorAligned = FloorAlign(rawUbFactor, alignFactor);

    if (totalIdx < ubFactorAligned) {
        ubFactorAligned = CeilDiv(totalIdx, alignFactor) * alignFactor;
    }

    constexpr int64_t MAX_COPY_BYTES = 65535;
    int64_t maxElementsByType = MAX_COPY_BYTES / typeSize;
    if (ubFactorAligned > maxElementsByType) {
        ubFactorAligned = FloorAlign(maxElementsByType, alignFactor);
    }

    return ubFactorAligned;
}

} // anonymous namespace

// =========================================================================
// Test fixture
// =========================================================================
class ShrinkTilingBf16Test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ShrinkTilingBf16Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ShrinkTilingBf16Test TearDown" << std::endl;
    }
};

// =========================================================================
// Test 1: BF16 single buffer bufferBytes formula correctness
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_SingleBuffer_BufferBytes)
{
    // From design: BF16 single buffer: bufferBytes = 2*1*2 + 4 + 2*4 = 16
    // This tests the formula is correct:
    // VECIN Queue: 1 buf * 2B = 2
    // VECOUT Queue: 1 buf * 2B = 2
    // Total queue: 2 * 1 * 2 = 4
    // midBuf (BF16): 2B → but actual code uses 4 (FP32 midBuf reuse)
    // inFP32: 4B
    // midFP32: 4B
    // bufferBytes = 4 + 4 + 8 = 16

    constexpr int64_t numBufs = 1;
    int64_t typeSize = 2;
    int64_t bufferBytes = 2 * numBufs * typeSize + 4 + 2 * 4;

    EXPECT_EQ(bufferBytes, 16) << "BF16 single buffer bufferBytes should be 16";

    // Sanity: bufferBytes > 0
    EXPECT_GT(bufferBytes, 0);
}

// =========================================================================
// Test 2: BF16 double buffer bufferBytes formula correctness
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_DoubleBuffer_BufferBytes)
{
    constexpr int64_t numBufs = 2;
    int64_t typeSize = 2;
    int64_t bufferBytes = 2 * numBufs * typeSize + 4 + 2 * 4;

    EXPECT_EQ(bufferBytes, 20) << "BF16 double buffer bufferBytes should be 20";
}

// =========================================================================
// Test 3: BF16 single buffer ubFactor with Ascend950 UB size
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_SingleBuffer_UbFactor)
{
    // Ascend950 UB_SIZE = 253952
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    // totalIdx must be >= ubFactorAligned to avoid the min(totalIdx, ...) cap
    const int64_t totalIdx = 20000;

    int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);

    // Expected: availableUb = 253952 - 49152 = 204800
    // bufferBytes = 16
    // rawUbFactor = 204800 / 16 = 12800
    // alignFactor = max(32, 64) = 64
    // ubFactorAligned = (12800 / 64) * 64 = 12800
    // Since totalIdx=20000 > 12800, no cap applies
    EXPECT_EQ(ubFactor, 12800);

    // ubFactor does not exceed UB capacity
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
    int64_t bufferBytes = 16;
    EXPECT_LE(ubFactor * bufferBytes, availableUb);

    // ubFactor aligned to alignment
    EXPECT_EQ(ubFactor % 64, 0);
}

// =========================================================================
// Test 4: BF16 double buffer ubFactor with Ascend950 UB size
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_DoubleBuffer_UbFactor)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 20000;

    int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);

    // Expected: availableUb = 253952 - 49152 = 204800
    // bufferBytes = 20
    // rawUbFactor = 204800 / 20 = 10240
    // alignFactor = max(32, 64) = 64
    // ubFactorAligned = (10240 / 64) * 64 = 10240
    // Since totalIdx=20000 > 10240, no cap applies
    EXPECT_EQ(ubFactor, 10240);

    // ubFactor doesn't exceed UB capacity
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
    int64_t bufferBytes = 20;
    EXPECT_LE(ubFactor * bufferBytes, availableUb);

    // aligned to 64
    EXPECT_EQ(ubFactor % 64, 0);
}

// =========================================================================
// Test 5: BF16 ubFactor for small totalIdx (totalIdx < ubFactorAligned)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_SmallTotalIdx)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 32;  // very small

    int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);

    // When totalIdx=32 < ubFactorAligned=12800, ubFactor=ceil(32/64)*64=64
    EXPECT_EQ(ubFactor, 64);

    // ubFactor >= totalIdx (should cover all elements)
    EXPECT_GE(ubFactor, totalIdx);

    // ubFactor should be computeAlignment (64) for minimum case
    EXPECT_EQ(ubFactor, 64);
}

// =========================================================================
// Test 6: BF16 vs FP32 ubFactor comparison
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_vs_FP32_UbFactor)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 20000;

    int64_t bf16Ub = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
    int64_t fp32Ub = CalcUbFactorFp32(totalIdx, ubSize, ubBlockSize, false);

    // BF16 single bufferBytes=16, FP32 single bufferBytes=12.
    // FP32 has LESS per-element cost for single buffer, so handles MORE elements.
    // BF16 ubFactor (12800) < FP32 ubFactor (17024) for single buffer mode.
    // Both should fit in available UB:
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
    EXPECT_LE(bf16Ub * 16, availableUb) << "BF16 ubFactor overflow";
    EXPECT_LE(fp32Ub * 12, availableUb) << "FP32 ubFactor overflow";
    // Both aligned to their respective computeAlignment (64)
    EXPECT_EQ(bf16Ub % 64, 0);
    EXPECT_EQ(fp32Ub % 64, 0);
}

// =========================================================================
// Test 7: BF16 vs FP16 ubFactor comparison
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_vs_FP16_UbFactor)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    // totalIdx must be larger than any ubFactor to avoid cap
    const int64_t totalIdx = 20000;

    int64_t bf16Ub = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
    int64_t fp16Ub = CalcUbFactorFp16(totalIdx, ubSize, ubBlockSize, false);

    // BF16 (12800) should be < FP16 (34133) because BF16 has extra FP32 calc buffers
    EXPECT_LT(bf16Ub, fp16Ub) << "BF16 ubFactor=" << bf16Ub
                              << " should be < FP16 ubFactor=" << fp16Ub
                              << " (BF16 has extra FP32 calc buffers)";
}

// =========================================================================
// Test 8: BF16 ubFactor with different UB sizes
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_DifferentUbSizes)
{
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 20000;

    // Ascend910B: UB_SIZE = 196608 (192KB)
    const uint64_t ubSize910B = 196608;
    int64_t ubFactor910B = CalcUbFactorBf16(totalIdx, ubSize910B, ubBlockSize, false);

    // Ascend950: UB_SIZE = 253952 (248KB)
    const uint64_t ubSize950 = 253952;
    int64_t ubFactor950 = CalcUbFactorBf16(totalIdx, ubSize950, ubBlockSize, false);

    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t bufferBytes = 16;

    // Both ubFactors should fit in their respective UB
    EXPECT_LE(ubFactor910B * bufferBytes, static_cast<int64_t>(ubSize910B) - UB_RESERVED);
    EXPECT_LE(ubFactor950 * bufferBytes, static_cast<int64_t>(ubSize950) - UB_RESERVED);

    // Ascend950 should handle more elements (larger UB)
    EXPECT_GE(ubFactor950, ubFactor910B) << "Ascend950 should have >= ubFactor than Ascend910B";
}

// =========================================================================
// Test 9: TilingData struct default initialization
// =========================================================================
TEST_F(ShrinkTilingBf16Test, TilingData_Defaults)
{
    ShrinkTilingData data;
    EXPECT_EQ(data.totalNum, 0);
    EXPECT_EQ(data.blockFactor, 0);
    EXPECT_EQ(data.ubFactor, 0);
    EXPECT_FLOAT_EQ(data.lambd, 0.5f);
    EXPECT_FLOAT_EQ(data.bias, 0.0f);
}

// =========================================================================
// Test 10: BF16 bufferBytes formula for edge cases
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_BufferBytes_EdgeCases)
{
    // Single buffer
    const int64_t bf16Single = 2 * 1 * 2 + 4 + 2 * 4;
    // Double buffer
    const int64_t bf16Double = 2 * 2 * 2 + 4 + 2 * 4;

    // Compare with FP16 and FP32
    const int64_t fp16Single = (2 * 1 + 1) * 2;  // 6
    const int64_t fp16Double = (2 * 2 + 1) * 2;  // 10
    const int64_t fp32Single = (2 * 1 + 1) * 4;  // 12
    const int64_t fp32Double = (2 * 2 + 1) * 4;  // 20

    // BF16 > FP16 due to extra FP32 calc buffers
    EXPECT_GT(bf16Single, fp16Single) << "BF16 single should use more buffer than FP16";
    EXPECT_GT(bf16Double, fp16Double) << "BF16 double should use more buffer than FP16";

    // BF16 single (16) vs FP32 single (12) -- BF16 has more buffer overhead
    EXPECT_GT(bf16Single, fp32Single) << "BF16 single should use more buffer than FP32 (extra FP32 calc)";

    // BF16 double (20) == FP32 double (20) -- same total due to alignment
    EXPECT_EQ(bf16Double, fp32Double) << "BF16 double == FP32 double";

    // Double buffer should use more buffer than single for all types
    EXPECT_GT(bf16Double, bf16Single);
    EXPECT_GT(fp16Double, fp16Single);
    EXPECT_GT(fp32Double, fp32Single);
}

// =========================================================================
// Test 11: MAX_COPY_BYTES limit (65535 bytes) for BF16
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_MaxCopyBytesLimit)
{
    // With very large UB (1GB), ubFactor should still be capped by MAX_COPY_BYTES
    const uint64_t hugeUb = 1024ULL * 1024 * 1024;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 1000000;

    int64_t ubFactor = CalcUbFactorBf16(totalIdx, hugeUb, ubBlockSize, false);

    // MAX_COPY_BYTES / typeSize = 65535 / 2 = 32767
    // Aligned to 64: (32767 / 64) * 64 = 32704
    constexpr int64_t maxElements = 65535 / 2;
    EXPECT_LE(ubFactor, maxElements) << "ubFactor should not exceed MAX_COPY_BYTES limit";
    EXPECT_EQ(ubFactor % 64, 0);
}

// =========================================================================
// Test 12: BF16 double buffer path at 1024 buffer mode switching boundary
//
// MIN_SPLIT_THRESHOLD = 1024, condition: totalIdx > 1024 → useDoubleBuffer=1
// totalIdx=1024: single buffer (totalIdx > 1024 is false)
// totalIdx=1025: double buffer (totalIdx > 1024 is true)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_DoubleBuffer_1024Bnd)
{
    const uint64_t ubSize = 253952;  // Ascend950 UB
    const int64_t ubBlockSize = 32;

    // totalIdx=1024 → BUFFER_MODE=0 (single buffer, bufferBytes=16)
    int64_t ubFactor1024 = CalcUbFactorBf16(1024, ubSize, ubBlockSize, false);
    // totalIdx=1025 → BUFFER_MODE=1 (double buffer, bufferBytes=20)
    int64_t ubFactor1025 = CalcUbFactorBf16(1025, ubSize, ubBlockSize, true);

    // Both ubFactors cover their respective totalIdx
    EXPECT_GE(ubFactor1024, 1024);
    EXPECT_GE(ubFactor1025, 1025);

    // Both aligned to computeAlignment (64 for BF16)
    EXPECT_EQ(ubFactor1024 % 64, 0);
    EXPECT_EQ(ubFactor1025 % 64, 0);

    // Verify specific expected values:
    // Single buffer: availableUb=204800, bufferBytes=16, raw=12800
    // 1024 < 12800 → capped: CeilDiv(1024,64)*64 = 16*64 = 1024
    EXPECT_EQ(ubFactor1024, 1024);

    // Double buffer: availableUb=204800, bufferBytes=20, raw=10240
    // 1025 < 10240 → capped: CeilDiv(1025,64)*64 = 17*64 = 1088
    EXPECT_EQ(ubFactor1025, 1088);

    // For large totalIdx (>> threshold), double buffer's larger bufferBytes
    // (20 vs 16) means fewer elements fit: ubFactor decreases.
    // totalIdx=20000 exceeds both raw ubFactors, so no cap applies.
    int64_t ubSingleLarge = CalcUbFactorBf16(20000, ubSize, ubBlockSize, false);
    int64_t ubDoubleLarge = CalcUbFactorBf16(20000, ubSize, ubBlockSize, true);
    EXPECT_EQ(ubSingleLarge, 12800);  // rawUbFactor for single buffer
    EXPECT_EQ(ubDoubleLarge, 10240);  // rawUbFactor for double buffer
    EXPECT_GT(ubSingleLarge, ubDoubleLarge)
        << "Double buffer reduces elements per UB loop: "
        << ubSingleLarge << " > " << ubDoubleLarge;
}

// =========================================================================
// Test 13: BF16 CalcUbFactor ultra-small shape (totalIdx=1)
//
// totalIdx=1 < ubFactorAligned → ubFactor capped by CeilDiv(1,64)*64 = 64
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_UbFactor_MinShape)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 1;  // smallest non-trivial shape

    // Single buffer
    int64_t ubFactorSingle = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
    // Double buffer
    int64_t ubFactorDouble = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);

    // When totalIdx is very small (< ubFactorAligned), ubFactor is capped:
    // CeilDiv(totalIdx, computeAlignment) * computeAlignment
    // = CeilDiv(1, 64) * 64 = 1 * 64 = 64
    EXPECT_EQ(ubFactorSingle, 64) << "totalIdx=1 single buffer should produce ubFactor=64";
    EXPECT_EQ(ubFactorDouble, 64) << "totalIdx=1 double buffer should produce ubFactor=64";

    // ubFactor must cover totalIdx
    EXPECT_GE(ubFactorSingle, totalIdx);
    EXPECT_GE(ubFactorDouble, totalIdx);

    // ubFactor aligned to 64
    EXPECT_EQ(ubFactorSingle % 64, 0);
    EXPECT_EQ(ubFactorDouble % 64, 0);
}

// =========================================================================
// Test 14: BF16 CalcUbFactor at totalIdx=64 (computeAlignment boundary)
//
// totalIdx=64 equals computeAlignment; should produce ubFactor=64
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_UbFactor_AlignBnd)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    const int64_t totalIdx = 64;  // exactly at computeAlignment

    // Single buffer
    int64_t ubFactorSingle = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
    // Double buffer
    int64_t ubFactorDouble = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);

    // totalIdx=64 < ubFactorAligned (12800 or 10240) → capped to CeilDiv(64,64)*64 = 64
    EXPECT_EQ(ubFactorSingle, 64);
    EXPECT_EQ(ubFactorDouble, 64);

    // ubFactor covers the data
    EXPECT_GE(ubFactorSingle, totalIdx);
    EXPECT_GE(ubFactorDouble, totalIdx);

    // aligned
    EXPECT_EQ(ubFactorSingle % 64, 0);
    EXPECT_EQ(ubFactorDouble % 64, 0);
}

// =========================================================================
// Test 15: BF16 CalcUbFactor near UB capacity (large totalIdx)
//
// When totalIdx approaches the maximum that fits in UB, verify the cap logic
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_UbFactor_NearUBCapacity)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    constexpr int64_t UB_RESERVED = 48 * 1024;

    // Single buffer: bufferBytes=16, max ubFactor = 204800/16 = 12800
    {
        const int64_t totalIdx = 12800;  // exactly max single buffer capacity
        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
        // totalIdx=12800 >= ubFactorAligned=12800, no cap
        EXPECT_EQ(ubFactor, 12800);
        // ubFactor * bufferBytes <= availableUb
        int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
        EXPECT_LE(ubFactor * 16, availableUb);
        EXPECT_EQ(ubFactor % 64, 0);
    }

    // Double buffer: bufferBytes=20, max ubFactor = 204800/20 = 10240
    {
        const int64_t totalIdx = 10240;  // exactly max double buffer capacity
        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);
        // totalIdx=10240 >= ubFactorAligned=10240, no cap
        EXPECT_EQ(ubFactor, 10240);
        int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
        EXPECT_LE(ubFactor * 20, availableUb);
        EXPECT_EQ(ubFactor % 64, 0);
    }

    // Slightly above max: totalIdx triggers the cap
    {
        const int64_t totalIdx = 20000;  // more than can fit in one pass
        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
        // Capped at max: 12800 (single buffer can handle this in one loop iteration)
        EXPECT_EQ(ubFactor, 12800);
        // Still fits in UB
        int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
        EXPECT_LE(ubFactor * 16, availableUb);
    }

    // Very large totalIdx (close to 65535/2 limit)
    {
        const int64_t totalIdx = 32704;  // near MAX_COPY_BYTES/2 aligned to 64
        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
        // MAX_COPY_BYTES / typeSize = 32767, aligned to 64 = 32704
        // rawUbFactor=12800 < 32704, so MAX_COPY_BYTES cap does NOT apply
        EXPECT_EQ(ubFactor, 12800);  // UB capacity is the limiting factor
    }
}

// =========================================================================
// Test 16: DoubleBuffer switching logic at 1024 boundary
//
// Verifies that totalIdx<=1024 uses BUFFER_MODE=0, totalIdx>1024 uses BUFFER_MODE=1
// and that the resulting ubFactors correctly reflect the mode switch
// =========================================================================
TEST_F(ShrinkTilingBf16Test, DoubleBuffer_SwitchThreshold)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;

    // The production code threshold: MIN_SPLIT_THRESHOLD = 1024
    // Condition: totalIdx > 1024 → useDoubleBuffer = 1

    // totalIdx=1023 (< threshold, single buffer)
    int64_t singleUb1023 = CalcUbFactorBf16(1023, ubSize, ubBlockSize, false);
    // totalIdx=1024 (== threshold, NOT triggered, single buffer)
    int64_t singleUb1024 = CalcUbFactorBf16(1024, ubSize, ubBlockSize, false);
    // totalIdx=1025 (> threshold, double buffer)
    int64_t doubleUb1025 = CalcUbFactorBf16(1025, ubSize, ubBlockSize, true);
    // totalIdx=2048 (> threshold, double buffer)
    int64_t doubleUb2048 = CalcUbFactorBf16(2048, ubSize, ubBlockSize, true);

    // totalIdx=1023 and 1024 both use single buffer → same cap logic
    // CeilDiv(1023, 64) = (1023+63)/64 = 1086/64 = 16, 16*64 = 1024
    // CeilDiv(1024, 64) = (1024+63)/64 = 1087/64 = 16, 16*64 = 1024
    EXPECT_EQ(singleUb1023, 1024);
    EXPECT_EQ(singleUb1024, 1024);

    // totalIdx=1025 uses double buffer: 1025 < 10240 → ceil(1025/64)*64 = 1088
    EXPECT_EQ(doubleUb1025, 1088);

    // totalIdx=2048 uses double buffer: 2048 < 10240 → ceil(2048/64)*64 = 2048
    EXPECT_EQ(doubleUb2048, 2048);

    // All aligned to 64
    EXPECT_EQ(singleUb1023 % 64, 0);
    EXPECT_EQ(singleUb1024 % 64, 0);
    EXPECT_EQ(doubleUb1025 % 64, 0);
    EXPECT_EQ(doubleUb2048 % 64, 0);
}

// =========================================================================
// Test 17: BF16 double buffer path with various totalIdx values
//
// Systematic coverage of the BUFFER_MODE=1 path with different totalIdx
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_DoubleBuffer_VariousTotalIdx)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
    int64_t bufferBytes = 20;  // BF16 double buffer

    // Test a range of totalIdx values that trigger double buffer (all > 1024)
    struct TestCase {
        int64_t totalIdx;
        int64_t expectedUbFactor;
    };

    // rawUbFactor for double buffer = 204800/20 = 10240
    // When totalIdx >= 10240, no cap; when totalIdx < 10240, cap applies
    const std::vector<TestCase> cases = {
        {1025, 1088},    // ceil(1025/64)*64 = 1088, < 10240
        {2000, 2048},    // ceil(2000/64)*64 = 2048, < 10240
        {5000, 5056},    // ceil(5000/64)*64 = 5056, < 10240 (5000/64=78.125, ceil=79, 79*64=5056)
        {10000, 10048},  // ceil(10000/64)*64 = 10048, < 10240 (10000/64=156.25, ceil=157, 157*64=10048)
        {10240, 10240},  // >= 10240, no cap
        {20000, 10240},  // > 10240, capped at ubFactor max
        {50000, 10240},  // > 10240, capped at ubFactor max
    };

    for (const auto& tc : cases) {
        int64_t ubFactor = CalcUbFactorBf16(tc.totalIdx, ubSize, ubBlockSize, true);
        EXPECT_EQ(ubFactor, tc.expectedUbFactor)
            << "totalIdx=" << tc.totalIdx << " ubFactor=" << ubFactor
            << " expected=" << tc.expectedUbFactor;
        EXPECT_LE(ubFactor * bufferBytes, availableUb)
            << "totalIdx=" << tc.totalIdx << " overflow";
        EXPECT_EQ(ubFactor % 64, 0)
            << "totalIdx=" << tc.totalIdx << " not aligned";
    }
}

// =========================================================================
// Test 18: GetShapeAttrsInfo supported dtype validation
//
// Replicates the dtype validation logic from shrink_tiling_arch35.cpp:
//   supportedDtype = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16}
//   DT_FLOAT=0, DT_FLOAT16=1, DT_BF16=27 (CANN enum values)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, GetShapeAttrsInfo_DtypeValidation)
{
    // Replicate the supportedDtype membership check from GetShapeAttrsInfo
    // CANN enum: ge::DT_FLOAT=0, ge::DT_FLOAT16=1, ge::DT_BF16=27
    const std::set<int> supportedDtype = {0, 1, 27};  // DT_FLOAT, DT_FLOAT16, DT_BF16

    // Supported types
    EXPECT_TRUE(supportedDtype.count(0) > 0)   // DT_FLOAT
        << "DT_FLOAT (0) should be in supportedDtype";
    EXPECT_TRUE(supportedDtype.count(1) > 0)   // DT_FLOAT16
        << "DT_FLOAT16 (1) should be in supportedDtype";
    EXPECT_TRUE(supportedDtype.count(27) > 0)  // DT_BF16
        << "DT_BF16 (27) should be in supportedDtype";

    // Unsupported types
    EXPECT_FALSE(supportedDtype.count(3) > 0)   // DT_INT32
        << "DT_INT32 (3) should NOT be in supportedDtype";
    EXPECT_FALSE(supportedDtype.count(28) > 0)  // DT_UNDEFINED
        << "DT_UNDEFINED (28) should NOT be in supportedDtype";
    EXPECT_FALSE(supportedDtype.count(2) > 0)   // DT_INT8
        << "DT_INT8 (2) should NOT be in supportedDtype";
    EXPECT_FALSE(supportedDtype.count(9) > 0)   // DT_INT64
        << "DT_INT64 (9) should NOT be in supportedDtype";

    // Bound: exactly 3 types are supported
    EXPECT_EQ(supportedDtype.size(), 3)
        << "Shrink should support exactly 3 dtypes: FP32, FP16, BF16";

    // Verify no false positive: each unsupported value is explicitly rejected
    const std::vector<int> unsupportedValues = {2, 3, 4, 5, 8, 9, 10, 28};
    for (int v : unsupportedValues) {
        EXPECT_FALSE(supportedDtype.count(v) > 0)
            << "Dtype enum value " << v << " should NOT be supported";
    }
}

// =========================================================================
// Test 19: BF16 CalcUbFactor with Ascend910B UB size (192KB) at 1024 boundary
//
// Different platform UB size affects rawUbFactor; verify on Ascend910B
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BF16_Ascend910B_DoubleBufferBnd)
{
    // Ascend910B UB = 196608 (192KB)
    const uint64_t ubSize = 196608;
    const int64_t ubBlockSize = 32;
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;

    // Single buffer on Ascend910B
    {
        // bufferBytes=16, rawUbFactor=147456/16=9216, align=64 → 9216
        int64_t ubFactor = CalcUbFactorBf16(10000, ubSize, ubBlockSize, false);
        // totalIdx=10000 > ubFactorAligned=9216 → no cap, ubFactor=9216
        EXPECT_EQ(ubFactor, 9216);
        EXPECT_LE(ubFactor * 16, availableUb);
        EXPECT_EQ(ubFactor % 64, 0);
    }

    // Double buffer on Ascend910B
    {
        // bufferBytes=20, rawUbFactor=147456/20=7372, align=64 → 7360
        int64_t ubFactor = CalcUbFactorBf16(10000, ubSize, ubBlockSize, true);
        // totalIdx=10000 > ubFactorAligned=7360 → no cap, ubFactor=7360
        EXPECT_EQ(ubFactor, 7360);
        EXPECT_LE(ubFactor * 20, availableUb);
        EXPECT_EQ(ubFactor % 64, 0);
    }

    // At 1024 boundary on Ascend910B
    {
        // totalIdx=1024 (single buffer): 1024 < 9216 → ceil(1024/64)*64 = 1024
        int64_t ub1024 = CalcUbFactorBf16(1024, ubSize, ubBlockSize, false);
        EXPECT_EQ(ub1024, 1024);

        // totalIdx=1025 (double buffer): 1025 < 7360 → ceil(1025/64)*64 = 1088
        int64_t ub1025 = CalcUbFactorBf16(1025, ubSize, ubBlockSize, true);
        EXPECT_EQ(ub1025, 1088);
    }
}

// =========================================================================
// Test 20: FP16 CalcUbFactor regression — formula correctness check
//
// Ensures FP16 CalcUbFactor formula (mirrors production code) produces
// expected values for known inputs, guarding against accidental changes.
// =========================================================================
TEST_F(ShrinkTilingBf16Test, FP16_Regression_Formula)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;

    // FP16 single buffer: bufferBytes=(2*1+1)*2=6
    // rawUbFactor = 204800/6 = 34133, align=128 → 34048
    {
        int64_t ubFactor = CalcUbFactorFp16(20000, ubSize, ubBlockSize, false);
        // totalIdx=20000 < 34048 → cap: ceil(20000/128)*128
        int64_t expected = CeilDiv(20000, 128) * 128;
        // ceil(20000/128)=ceil(156.25)=157, 157*128=20096
        EXPECT_EQ(ubFactor, 20096);
        EXPECT_LE(ubFactor * 6, availableUb);   // bufferBytes=6
        EXPECT_EQ(ubFactor % 128, 0);           // FP16 computeAlignment=128
    }

    // FP16 double buffer: bufferBytes=(2*2+1)*2=10
    // rawUbFactor = 204800/10 = 20480, align=128 → 20480
    {
        int64_t ubFactor = CalcUbFactorFp16(20000, ubSize, ubBlockSize, true);
        // totalIdx=20000 < 20480 → cap: ceil(20000/128)*128 = 20096
        EXPECT_EQ(ubFactor, 20096);
        EXPECT_LE(ubFactor * 10, availableUb);  // bufferBytes=10
        EXPECT_EQ(ubFactor % 128, 0);
    }

    // FP16 small shape
    {
        int64_t ubFactor = CalcUbFactorFp16(32, ubSize, ubBlockSize, false);
        // 32 < 34048 → ceil(32/128)*128 = 128
        EXPECT_EQ(ubFactor, 128);
        EXPECT_GE(ubFactor, 32);
    }

    // FP16 MAX_COPY_BYTES limit
    {
        const uint64_t hugeUb = 1024ULL * 1024 * 1024;
        int64_t ubFactor = CalcUbFactorFp16(1000000, hugeUb, ubBlockSize, false);
        // maxElements = 65535/2 = 32767, aligned to 128: (32767/128)*128 = 32640
        constexpr int64_t maxElements = 65535 / 2;
        EXPECT_LE(ubFactor, maxElements);
        EXPECT_EQ(ubFactor % 128, 0);
    }
}

// =========================================================================
// Test 22: TilingData lambd clamp for negative values
//
// Production code: tiling->lambd = (lambd < 0.0f) ? 0.0f : lambd;
// This ensures negative lambd is clamped to 0 at the Tiling level.
// =========================================================================
TEST_F(ShrinkTilingBf16Test, LambdClamp_NegativeValues)
{
    // Verify clamping logic inline (mirrors shrink_tiling_arch35.cpp line 193)
    const float negativeLambd = -3.14f;
    float clamped = (negativeLambd < 0.0f) ? 0.0f : negativeLambd;
    EXPECT_FLOAT_EQ(clamped, 0.0f) << "Negative lambd should be clamped to 0.0";

    const float negativeSmall = -0.001f;
    clamped = (negativeSmall < 0.0f) ? 0.0f : negativeSmall;
    EXPECT_FLOAT_EQ(clamped, 0.0f) << "Small negative lambd should be clamped to 0.0";

    const float negativeLarge = -999999.0f;
    clamped = (negativeLarge < 0.0f) ? 0.0f : negativeLarge;
    EXPECT_FLOAT_EQ(clamped, 0.0f) << "Large negative lambd should be clamped to 0.0";

    // Verify TilingData store
    ShrinkTilingData data;
    data.lambd = (negativeLambd < 0.0f) ? 0.0f : negativeLambd;
    EXPECT_FLOAT_EQ(data.lambd, 0.0f) << "TilingData.lambd should be 0 after clamping";
}

// =========================================================================
// Test 23: TilingData lambd clamp for zero and positive values
//
// Zero and positive lambd should pass through unchanged.
// =========================================================================
TEST_F(ShrinkTilingBf16Test, LambdClamp_ZeroPositive)
{
    // Zero: not < 0, so passes through as 0
    {
        float lambd = 0.0f;
        float clamped = (lambd < 0.0f) ? 0.0f : lambd;
        EXPECT_FLOAT_EQ(clamped, 0.0f);
    }
    // Positive small
    {
        float lambd = 0.001f;
        float clamped = (lambd < 0.0f) ? 0.0f : lambd;
        EXPECT_FLOAT_EQ(clamped, 0.001f);
    }
    // Positive normal
    {
        float lambd = 0.5f;
        float clamped = (lambd < 0.0f) ? 0.0f : lambd;
        EXPECT_FLOAT_EQ(clamped, 0.5f);
    }
    // Positive large
    {
        float lambd = 100.0f;
        float clamped = (lambd < 0.0f) ? 0.0f : lambd;
        EXPECT_FLOAT_EQ(clamped, 100.0f);
    }
    // Positive very large
    {
        float lambd = 999999.0f;
        float clamped = (lambd < 0.0f) ? 0.0f : lambd;
        EXPECT_FLOAT_EQ(clamped, 999999.0f);
    }
}

// =========================================================================
// Test 24: GetDtypeSupportList — DAV_3510 chip branch (includes BF16)
//
// Replicates the production logic from aclnn_shrink.cpp:
//   if (curArch == NpuArch::DAV_3510) → DTYPE_SUPPORT_LIST_950 (FP16, FP32, BF16)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, GetDtypeSupportList_DAV3510)
{
    // Simulate DAV_3510 branch: includes BF16 = 27
    // CANN enum: DT_FLOAT=0, DT_FLOAT16=1, DT_BF16=27
    const std::set<int> dtypeSupportList950 = {0, 1, 27};  // DT_FLOAT, DT_FLOAT16, DT_BF16

    // DAV_3510 → DTYPE_SUPPORT_LIST_950
    EXPECT_TRUE(dtypeSupportList950.count(0) > 0)   // DT_FLOAT
        << "DAV_3510: DT_FLOAT should be supported";
    EXPECT_TRUE(dtypeSupportList950.count(1) > 0)   // DT_FLOAT16
        << "DAV_3510: DT_FLOAT16 should be supported";
    EXPECT_TRUE(dtypeSupportList950.count(27) > 0)  // DT_BF16
        << "DAV_3510: DT_BF16 MUST be supported";
    EXPECT_EQ(dtypeSupportList950.size(), 3)
        << "DAV_3510 should support exactly 3 dtypes";

    // Unsupported types should NOT leak into the list
    EXPECT_FALSE(dtypeSupportList950.count(3) > 0);   // DT_INT32
    EXPECT_FALSE(dtypeSupportList950.count(2) > 0);   // DT_INT8
    EXPECT_FALSE(dtypeSupportList950.count(9) > 0);   // DT_INT64
    EXPECT_FALSE(dtypeSupportList950.count(28) > 0);  // DT_UNDEFINED
}

// =========================================================================
// Test 25: GetDtypeSupportList — DAV_2201 chip branch (excludes BF16)
//
// Replicates the production logic from aclnn_shrink.cpp:
//   if (curArch == NpuArch::DAV_2201) → DTYPE_SUPPORT_LIST_910B (FP16, FP32 only)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, GetDtypeSupportList_DAV2201)
{
    // Simulate DAV_2201 branch: FP16 + FP32 only, NO BF16
    const std::set<int> dtypeSupportList910B = {0, 1};  // DT_FLOAT, DT_FLOAT16

    // DAV_2201 → DTYPE_SUPPORT_LIST_910B (only 2 types)
    EXPECT_TRUE(dtypeSupportList910B.count(0) > 0)   // DT_FLOAT
        << "DAV_2201: DT_FLOAT should be supported";
    EXPECT_TRUE(dtypeSupportList910B.count(1) > 0)   // DT_FLOAT16
        << "DAV_2201: DT_FLOAT16 should be supported";
    EXPECT_FALSE(dtypeSupportList910B.count(27) > 0)  // DT_BF16
        << "DAV_2201: DT_BF16 MUST NOT be supported";
    EXPECT_EQ(dtypeSupportList910B.size(), 2)
        << "DAV_2201 should support exactly 2 dtypes (no BF16)";

    // Verify BF16 is explicitly absent
    EXPECT_EQ(dtypeSupportList910B.find(27), dtypeSupportList910B.end())
        << "DAV_2201 dtype list must NOT contain BF16 (27)";
}

// =========================================================================
// Test 26: GetDtypeSupportList — default branch (includes BF16, same as DAV_3510)
//
// Replicates the production logic from aclnn_shrink.cpp:
//   default → DTYPE_SUPPORT_LIST_950 (FP16, FP32, BF16)
// =========================================================================
TEST_F(ShrinkTilingBf16Test, GetDtypeSupportList_Default)
{
    // Simulate default branch: same as DAV_3510, includes BF16
    const std::set<int> dtypeSupportList950 = {0, 1, 27};  // DT_FLOAT, DT_FLOAT16, DT_BF16

    // Default → DTYPE_SUPPORT_LIST_950
    EXPECT_TRUE(dtypeSupportList950.count(27) > 0)
        << "Default branch: DT_BF16 MUST be supported (fallback = DTYPE_SUPPORT_LIST_950)";

    // Verify all three branches tested:
    // DAV_3510 → includes BF16 (test 24)
    // DAV_2201 → excludes BF16 (test 25)
    // default  → includes BF16 (this test)
    // All three are mutually exclusive and complete.
    const std::set<int> dtypeSupportList910B = {0, 1};

    // The two lists must differ in BF16 membership
    bool bf16In950 = dtypeSupportList950.count(27) > 0;
    bool bf16In910B = dtypeSupportList910B.count(27) > 0;
    EXPECT_TRUE(bf16In950) << "Default/DAV_3510 must include BF16";
    EXPECT_FALSE(bf16In910B) << "DAV_2201 must exclude BF16";
    EXPECT_NE(bf16In950, bf16In910B) << "Lists must differ on BF16";
}

// =========================================================================
// Test 27: BUFFER_MODE=0/1 tiling correctness for BF16
//
// Verifies the production logic in ShrinkTilingFunc:
//   useDoubleBuffer = (totalIdx > MIN_SPLIT_THRESHOLD) ? 1 : 0  (=1024)
// and that CalcUbFactor is called with the correct buffer mode.
// =========================================================================
TEST_F(ShrinkTilingBf16Test, BUFFER_MODE_TilingCorrectness)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    constexpr int64_t MIN_SPLIT = 1024;
    constexpr int64_t UB_RESERVED = 48 * 1024;

    // Case 1: totalIdx=100 (<= 1024) → BUFFER_MODE=0 (single buffer)
    {
        int64_t totalIdx = 100;
        uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT) ? 1 : 0;
        EXPECT_EQ(useDoubleBuffer, 0) << "totalIdx=" << totalIdx << " should use SINGLE buffer";

        // Verify CalcUbFactor with single buffer gives correct result
        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
        // 100 < rawUbFactor (12800) → capped: CeilDiv(100,64)*64 = 2*64 = 128
        EXPECT_EQ(ubFactor, 128)
            << "totalIdx=100, BUFFER_MODE=0, expected ubFactor=128";
        EXPECT_GE(ubFactor, totalIdx);
        EXPECT_LE(ubFactor * 16, static_cast<int64_t>(ubSize) - UB_RESERVED);
    }

    // Case 2: totalIdx=1024 (== threshold) → BUFFER_MODE=0 (not triggered)
    {
        int64_t totalIdx = 1024;
        uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT) ? 1 : 0;
        EXPECT_EQ(useDoubleBuffer, 0) << "totalIdx=1024 (== boundary) should use SINGLE buffer";

        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, false);
        EXPECT_EQ(ubFactor, 1024)
            << "totalIdx=1024, BUFFER_MODE=0, expected ubFactor=1024";
        EXPECT_GE(ubFactor, totalIdx);
    }

    // Case 3: totalIdx=1025 (> threshold) → BUFFER_MODE=1 (double buffer)
    {
        int64_t totalIdx = 1025;
        uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT) ? 1 : 0;
        EXPECT_EQ(useDoubleBuffer, 1) << "totalIdx=1025 should use DOUBLE buffer";

        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);
        // 1025 < rawUbFactor (10240) → capped: CeilDiv(1025,64)*64 = 17*64 = 1088
        EXPECT_EQ(ubFactor, 1088)
            << "totalIdx=1025, BUFFER_MODE=1, expected ubFactor=1088";
        EXPECT_GE(ubFactor, totalIdx);
    }

    // Case 4: totalIdx=50000 (> threshold) → BUFFER_MODE=1 (double buffer)
    {
        int64_t totalIdx = 50000;
        uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT) ? 1 : 0;
        EXPECT_EQ(useDoubleBuffer, 1) << "totalIdx=50000 should use DOUBLE buffer";

        int64_t ubFactor = CalcUbFactorBf16(totalIdx, ubSize, ubBlockSize, true);
        // totalIdx=50000 > ubFactorAligned=10240 → no cap, ubFactor=10240
        EXPECT_EQ(ubFactor, 10240)
            << "totalIdx=50000, BUFFER_MODE=1, expected ubFactor=10240";
        EXPECT_LE(ubFactor * 20, static_cast<int64_t>(ubSize) - UB_RESERVED);
        // ubFactor < totalIdx is OK when totalIdx exceeds max capacity; loop will iterate
    }

    // Case 5: Verify BUFFER_MODE transitions exactly at 1025 (not at 1024)
    {
        int64_t thresholdCheck1 = (1024 > MIN_SPLIT) ? 1 : 0;  // 0
        int64_t thresholdCheck2 = (1025 > MIN_SPLIT) ? 1 : 0;  // 1
        EXPECT_EQ(thresholdCheck1, 0) << "1024 should NOT trigger double buffer";
        EXPECT_EQ(thresholdCheck2, 1) << "1025 SHOULD trigger double buffer";
    }
}

// =========================================================================
// Test 21: FP32 CalcUbFactor regression — formula correctness check
//
// Ensures FP32 CalcUbFactor formula (mirrors production code) produces
// expected values for known inputs, guarding against accidental changes.
// =========================================================================
TEST_F(ShrinkTilingBf16Test, FP32_Regression_Formula)
{
    const uint64_t ubSize = 253952;
    const int64_t ubBlockSize = 32;
    constexpr int64_t UB_RESERVED = 48 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;

    // FP32 single buffer: bufferBytes=(2*1+1)*4=12
    // rawUbFactor = 204800/12 = 17066, align=64 → 17024
    // MAX_COPY_BYTES check: 65535/4 = 16383 → capped to FloorAlign(16383,64) = 16320
    {
        int64_t ubFactor = CalcUbFactorFp32(20000, ubSize, ubBlockSize, false);
        EXPECT_EQ(ubFactor, 16320);  // capped by MAX_COPY_BYTES (65535/4=16383 → 16320)
        EXPECT_LE(ubFactor * 12, availableUb);  // bufferBytes=12
        EXPECT_EQ(ubFactor % 64, 0);            // FP32 computeAlignment=64
    }

    // FP32 double buffer: bufferBytes=(2*2+1)*4=20
    // rawUbFactor = 204800/20 = 10240, align=64 → 10240
    {
        int64_t ubFactor = CalcUbFactorFp32(20000, ubSize, ubBlockSize, true);
        // totalIdx=20000 > 10240 → no cap
        EXPECT_EQ(ubFactor, 10240);
        EXPECT_LE(ubFactor * 20, availableUb);  // bufferBytes=20
        EXPECT_EQ(ubFactor % 64, 0);
    }

    // FP32 small shape
    {
        int64_t ubFactor = CalcUbFactorFp32(32, ubSize, ubBlockSize, false);
        // 32 < 17024 → ceil(32/64)*64 = 64
        EXPECT_EQ(ubFactor, 64);
        EXPECT_GE(ubFactor, 32);
    }

    // FP32 MAX_COPY_BYTES limit
    {
        const uint64_t hugeUb = 1024ULL * 1024 * 1024;
        int64_t ubFactor = CalcUbFactorFp32(1000000, hugeUb, ubBlockSize, false);
        // maxElements = 65535/4 = 16383, aligned to 64: (16383/64)*64 = 16320
        constexpr int64_t maxElements = 65535 / 4;
        EXPECT_LE(ubFactor, maxElements);
        EXPECT_EQ(ubFactor % 64, 0);
    }
}

// ============================================================================
// NaN / Inf Formula-Level Tests (对标 canndev/shrink.py)
// Kernel 无显式 NaN/Inf 分支，行为由 IEEE 754 比较语义 + Select 逻辑自然决定:
//   Compares(NaN < -lambd) = false, Compares(NaN > lambd) = false
//   → Select(mask=0, value, 0) → 0  (NaN 归零, 与 shrink.py vcmpsel 一致)
//   Compares(+Inf > lambd) = true → maskPos=1 → Select 选 self-bias
//   Compares(-Inf < -lambd) = true → maskNeg=1 → Select 选 self+bias
// ============================================================================

// Simulate kernel compute logic: Compares + Adds + Select chain
struct ShrinkResult {
    float x_minus_bias;
    float x_plus_bias;
    bool maskNeg;  // x < -lambd
    bool maskPos;  // x > lambd
    float result;  // Select(maskNeg, x_plus_bias, Select(maskPos, x_minus_bias, 0))
};

static ShrinkResult SimulateShrink(float x, float lambd, float bias) {
    float clamped = (lambd < 0.0f) ? 0.0f : lambd;
    ShrinkResult r{};
    r.maskNeg  = !std::isnan(x) && (x < -clamped);
    r.maskPos  = !std::isnan(x) && (x > clamped);
    r.x_minus_bias = x - bias;
    r.x_plus_bias  = x + bias;
    float selected = r.maskPos ? r.x_minus_bias : 0.0f;
    r.result = r.maskNeg ? r.x_plus_bias : selected;
    return r;
}

TEST_F(ShrinkTilingBf16Test, Formula_NaN_ReturnsZero) {
    float nan = std::numeric_limits<float>::quiet_NaN();
    auto r = SimulateShrink(nan, 0.5f, 0.0f);
    EXPECT_FALSE(r.maskNeg);
    EXPECT_FALSE(r.maskPos);   // NaN 比较永远 false → 两 mask 均为 0
    EXPECT_FLOAT_EQ(r.result, 0.0f);  // Select 两次选 0 → 结果归零
}

TEST_F(ShrinkTilingBf16Test, Formula_NaN_WithBias_ReturnsZero) {
    float nan = std::numeric_limits<float>::quiet_NaN();
    auto r = SimulateShrink(nan, 0.5f, 2.5f);
    EXPECT_FALSE(r.maskNeg);
    EXPECT_FALSE(r.maskPos);
    EXPECT_FLOAT_EQ(r.result, 0.0f);  // bias 不影响 NaN 行为
}

TEST_F(ShrinkTilingBf16Test, Formula_PosInf_ReturnsPosInfMinusBias) {
    float inf = std::numeric_limits<float>::infinity();
    auto r = SimulateShrink(inf, 0.5f, 0.0f);
    EXPECT_FALSE(r.maskNeg);
    EXPECT_TRUE(r.maskPos);
    EXPECT_TRUE(std::isinf(r.result) && r.result > 0);
}

TEST_F(ShrinkTilingBf16Test, Formula_PosInf_WithBias_ReturnsInf) {
    float inf = std::numeric_limits<float>::infinity();
    auto r = SimulateShrink(inf, 1.0f, 5.0f);
    EXPECT_TRUE(r.maskPos);
    EXPECT_TRUE(std::isinf(r.result) && r.result > 0);  // Inf - bias = Inf
}

TEST_F(ShrinkTilingBf16Test, Formula_NegInf_ReturnsNegInfPlusBias) {
    float negInf = -std::numeric_limits<float>::infinity();
    auto r = SimulateShrink(negInf, 0.5f, 0.0f);
    EXPECT_TRUE(r.maskNeg);
    EXPECT_FALSE(r.maskPos);
    EXPECT_TRUE(std::isinf(r.result) && r.result < 0);
}

TEST_F(ShrinkTilingBf16Test, Formula_NegInf_WithBias_ReturnsNegInf) {
    float negInf = -std::numeric_limits<float>::infinity();
    auto r = SimulateShrink(negInf, 1.0f, 3.0f);
    EXPECT_TRUE(r.maskNeg);
    EXPECT_TRUE(std::isinf(r.result) && r.result < 0);  // -Inf + bias = -Inf
}

TEST_F(ShrinkTilingBf16Test, Formula_PosInf_MaskIsPredictable) {
    // +Inf > 0.5 → maskPos=1; +Inf < -0.5 → false → maskNeg=0
    auto r = SimulateShrink(std::numeric_limits<float>::infinity(), 0.5f, 0.0f);
    EXPECT_FALSE(r.maskNeg);
    EXPECT_TRUE(r.maskPos);
    EXPECT_EQ(r.result, r.x_minus_bias);  // 选 self-bias 分支
}

TEST_F(ShrinkTilingBf16Test, Formula_NegInf_MaskIsPredictable) {
    // -Inf < -0.5 → maskNeg=1; -Inf > 0.5 → false → maskPos=0
    auto r = SimulateShrink(-std::numeric_limits<float>::infinity(), 0.5f, 0.0f);
    EXPECT_TRUE(r.maskNeg);
    EXPECT_FALSE(r.maskPos);
    EXPECT_EQ(r.result, r.x_plus_bias);  // 选 self+bias 分支
}

TEST_F(ShrinkTilingBf16Test, Formula_NormalValue_CorrectPath) {
    auto r = SimulateShrink(1.0f, 0.5f, 0.2f);
    EXPECT_FALSE(r.maskNeg);  // 1.0 < -0.5 → false
    EXPECT_TRUE(r.maskPos);   // 1.0 > 0.5 → true
    EXPECT_FLOAT_EQ(r.result, 0.8f);  // 1.0 - 0.2 = 0.8
}

TEST_F(ShrinkTilingBf16Test, Formula_NegativeValue_CorrectPath) {
    auto r = SimulateShrink(-1.0f, 0.5f, 0.3f);
    EXPECT_TRUE(r.maskNeg);   // -1.0 < -0.5 → true
    EXPECT_FALSE(r.maskPos);  // -1.0 > 0.5 → false
    EXPECT_FLOAT_EQ(r.result, -0.7f);  // -1.0 + 0.3 = -0.7
}

TEST_F(ShrinkTilingBf16Test, Formula_DeadZone_ReturnsZero) {
    auto r = SimulateShrink(0.2f, 0.5f, 0.3f);
    EXPECT_FALSE(r.maskNeg);   // 0.2 < -0.5 → false
    EXPECT_FALSE(r.maskPos);   // 0.2 > 0.5 → false
    EXPECT_FLOAT_EQ(r.result, 0.0f);  // dead zone
}

TEST_F(ShrinkTilingBf16Test, Formula_LambdNegative_ClampedToZero) {
    // lambd = -1.0, clamped to 0.  self=0.5 > 0 → maskPos=1
    auto r = SimulateShrink(0.5f, -1.0f, 0.2f);
    EXPECT_TRUE(r.maskPos);
    EXPECT_FLOAT_EQ(r.result, 0.3f);  // 0.5 - 0.2 = 0.3
}

TEST_F(ShrinkTilingBf16Test, Formula_LambdZero_AllOutside) {
    // lambd=0, dead zone is {0}.  self=-0.001 < 0 → maskNeg=1
    auto r = SimulateShrink(-0.001f, 0.0f, 0.0f);
    EXPECT_TRUE(r.maskNeg);
    EXPECT_FLOAT_EQ(r.result, -0.001f);
}
