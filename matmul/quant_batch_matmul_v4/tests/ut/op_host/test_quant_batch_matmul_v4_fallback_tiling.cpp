/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_basic_block_tiling.h"

namespace optiling {
namespace matmul_v4 {

class BasicBlockTilingTestAccessor : public QuantBatchMatmulV4BasicBlockTiling {
public:
    using QuantBatchMatmulV4BasicBlockTiling::QuantBatchMatmulV4BasicBlockTiling;

    void CallGetNdBasicBlockBaseKSolution(int64_t baseM, int64_t baseN) { GetNdBasicBlockBaseKSolution(baseM, baseN); }

    bool CallGetFallbackBaseK() { return GetFallbackBaseK(); }

    bool CallGetFallbackTiling() { return GetFallbackTiling(); }

    BasicBlockParam& MutableBasicBlockParam() { return basicBlockParam_; }

    const vector<BasicBlockParam>& GetOptionalResults() const { return optionalResults_; }
};

// ===================== GetNdBasicBlockBaseKSolution =====================

struct NdSolutionCase {
    std::string name;
    int64_t baseM;
    int64_t baseN;
    int64_t kSize;
    int64_t mDim;
    int64_t nDim;
    int64_t l0aSize;
    int64_t l0bSize;
    double frequency;
    double hbmBW;
    double l2BW;
    int64_t blockNum;
    int64_t aDtypeBits;
    int64_t bDtypeBits;
    bool expectEarlyReturn;
    int64_t expectedBaseK;
    double expectedMte2BW;
    double expectedMte2MinBW;
    double expectedMte2BWRatio;
};

class TestGetNdBasicBlockBaseKSolution : public testing::TestWithParam<NdSolutionCase> {};

static const std::vector<NdSolutionCase> kNdSolutionCases = {
    {"normal", 128, 128, 256, 2, 4, 131072, 131072, 1800.0, 100.0, 200.0, 8, 8, 4, false, 256, 150.0, 1382.4,
     0.10850694444444443},
    {"baseK_clamped_by_kSize", 64, 64, 32, 2, 4, 131072, 131072, 1800.0, 100.0, 200.0, 8, 8, 4, false, 32, 150.0,
     2764.8, 0.05425347222222222},
    {"early_return_L0A_exceeded", 256, 256, 256, 2, 4, 1024, 131072, 1800.0, 100.0, 200.0, 8, 8, 4, true, 0, 0.0, 0.0,
     0.0},
    {"early_return_L0B_exceeded", 128, 128, 256, 2, 4, 131072, 1024, 1800.0, 100.0, 200.0, 8, 8, 4, true, 0, 0.0, 0.0,
     0.0},
};

TEST_P(TestGetNdBasicBlockBaseKSolution, ComputeBaseKSolution)
{
    const auto& c = GetParam();

    BasicBlockTilingTestAccessor tiling;
    tiling.SetQuantType(false);
    tiling.SetDtypeBits(c.aDtypeBits, c.bDtypeBits, 32, 32);

    PlatformParam platform;
    platform.blockNum = c.blockNum;
    platform.l0aSize = c.l0aSize;
    platform.l0bSize = c.l0bSize;
    platform.frequency = c.frequency;
    platform.hbmBW = c.hbmBW;
    platform.l2BW = c.l2BW;
    tiling.SetPlatformParam(platform);

    auto& param = tiling.MutableBasicBlockParam();
    param.kSize = c.kSize;
    param.mDim = c.mDim;
    param.nDim = c.nDim;

    constexpr int64_t SENTINEL = 999;
    param.basicBlock = {SENTINEL, SENTINEL, SENTINEL, -1.0, -1.0, -1.0, -1.0};
    const size_t optionalBefore = tiling.GetOptionalResults().size();

    tiling.CallGetNdBasicBlockBaseKSolution(c.baseM, c.baseN);

    const auto& bb = tiling.MutableBasicBlockParam().basicBlock;
    if (c.expectEarlyReturn) {
        EXPECT_EQ(bb.baseM, SENTINEL) << "case: " << c.name;
        EXPECT_EQ(bb.baseN, SENTINEL) << "case: " << c.name;
        EXPECT_EQ(bb.baseK, SENTINEL) << "case: " << c.name;
        EXPECT_EQ(tiling.GetOptionalResults().size(), optionalBefore) << "case: " << c.name;
    } else {
        EXPECT_EQ(bb.baseM, c.baseM) << "case: " << c.name;
        EXPECT_EQ(bb.baseN, c.baseN) << "case: " << c.name;
        EXPECT_EQ(bb.baseK, c.expectedBaseK) << "case: " << c.name;
        EXPECT_NEAR(bb.mte2BW, c.expectedMte2BW, 1e-6) << "case: " << c.name;
        EXPECT_NEAR(bb.mte2MinBW, c.expectedMte2MinBW, 1e-6) << "case: " << c.name;
        EXPECT_NEAR(bb.mte2BWRatio, c.expectedMte2BWRatio, 1e-9) << "case: " << c.name;
        EXPECT_DOUBLE_EQ(bb.mte2TailBWRatio, 0.0) << "case: " << c.name;
    }
}

INSTANTIATE_TEST_CASE_P(GetNdBasicBlockBaseKSolution, TestGetNdBasicBlockBaseKSolution,
                        testing::ValuesIn(kNdSolutionCases));

// ===================== GetFallbackBaseK =====================

struct FallbackBaseKCase {
    std::string name;
    int64_t baseM;
    int64_t baseN;
    int64_t kSize;
    int64_t l0aSize;
    int64_t l0bSize;
    bool weightNzFlag;
    bool transB;
    bool expectedResult;
    int64_t expectedBaseK;
};

class TestGetFallbackBaseK : public testing::TestWithParam<FallbackBaseKCase> {};

static const std::vector<FallbackBaseKCase> kFallbackBaseKCases = {
    {"ND_success", 256, 256, 256, 131072, 131072, false, true, true, 128},
    {"ND_fail_L0_too_small", 256, 256, 256, 1024, 1024, false, true, false, 0},
    {"ND_baseK_clamped_by_kSize", 256, 256, 64, 131072, 131072, false, true, true, 64},
    {"NZ_transB_success", 256, 256, 256, 131072, 131072, true, true, true, 128},
    {"NZ_noTransB_success", 256, 256, 256, 131072, 131072, true, false, true, 128},
    {"NZ_noTransB_baseN_unaligned", 256, 48, 256, 131072, 131072, true, false, false, 0},
    {"NZ_fail_L0_too_small", 256, 256, 256, 1024, 1024, true, true, false, 0},
};

TEST_P(TestGetFallbackBaseK, ComputeFallbackBaseK)
{
    const auto& c = GetParam();

    BasicBlockTilingTestAccessor tiling;
    tiling.SetAttr("test_op", false, c.transB, false, c.weightNzFlag);
    tiling.SetDtypeBits(8, 4, 32, 32);

    PlatformParam platform;
    platform.l0aSize = c.l0aSize;
    platform.l0bSize = c.l0bSize;
    tiling.SetPlatformParam(platform);

    auto& param = tiling.MutableBasicBlockParam();
    param.kSize = c.kSize;
    param.basicBlock.baseM = c.baseM;
    param.basicBlock.baseN = c.baseN;
    param.basicBlock.baseK = -1;

    bool ret = tiling.CallGetFallbackBaseK();

    EXPECT_EQ(ret, c.expectedResult) << "case: " << c.name;
    if (c.expectedResult) {
        EXPECT_EQ(tiling.MutableBasicBlockParam().basicBlock.baseK, c.expectedBaseK) << "case: " << c.name;
    }
}

INSTANTIATE_TEST_CASE_P(GetFallbackBaseK, TestGetFallbackBaseK, testing::ValuesIn(kFallbackBaseKCases));

// ===================== GetFallbackTiling =====================

struct FallbackTilingCase {
    std::string name;
    bool isMxType;
    bool weightNzFlag;
    bool transB;
    int64_t mSize;
    int64_t nSize;
    int64_t kSize;
    int64_t blockNum;
    int64_t l0aSize;
    int64_t l0bSize;
    int64_t aDtypeBits;
    int64_t bDtypeBits;
    bool expectedResult;
    int64_t expectedBaseM;
    int64_t expectedBaseN;
    int64_t expectedBaseK;
    int64_t expectedMDim;
    int64_t expectedNDim;
    int64_t expectedSingleM;
    int64_t expectedSingleN;
};

class TestGetFallbackTiling : public testing::TestWithParam<FallbackTilingCase> {};

static const std::vector<FallbackTilingCase> kFallbackTilingCases = {
    {"nonMx_ND", false, false, true, 512, 512, 256, 8, 131072, 131072, 8, 4, true, 256, 256, 128, 2, 2, 256, 256},
    {"Mx_ND", true, false, true, 512, 512, 256, 8, 131072, 131072, 8, 4, true, 256, 128, 128, 2, 4, 256, 128},
    {"Mx_NZ", true, true, true, 512, 512, 256, 8, 131072, 131072, 8, 4, true, 256, 128, 128, 2, 4, 256, 128},
    {"largeM", false, false, true, 2048, 512, 256, 8, 131072, 131072, 8, 4, true, 256, 256, 128, 8, 1, 256, 512},
    {"fallbackBaseK_fail", false, false, true, 512, 512, 256, 8, 1024, 1024, 8, 4, false, 256, 256, 0, 2, 2, 256, 256},
};

TEST_P(TestGetFallbackTiling, ComputeFallbackTiling)
{
    const auto& c = GetParam();

    BasicBlockTilingTestAccessor tiling;
    tiling.SetAttr("test_op", false, c.transB, false, c.weightNzFlag);
    tiling.SetQuantType(c.isMxType);
    tiling.SetDtypeBits(c.aDtypeBits, c.bDtypeBits, 32, 32);
    tiling.SetShape(c.mSize, c.nSize, c.kSize, 64);

    PlatformParam platform;
    platform.blockNum = c.blockNum;
    platform.l0aSize = c.l0aSize;
    platform.l0bSize = c.l0bSize;
    tiling.SetPlatformParam(platform);

    bool ret = tiling.CallGetFallbackTiling();

    const auto& param = tiling.MutableBasicBlockParam();
    EXPECT_EQ(ret, c.expectedResult) << "case: " << c.name;
    EXPECT_EQ(param.basicBlock.baseM, c.expectedBaseM) << "case: " << c.name;
    EXPECT_EQ(param.basicBlock.baseN, c.expectedBaseN) << "case: " << c.name;
    EXPECT_EQ(param.mDim, c.expectedMDim) << "case: " << c.name;
    EXPECT_EQ(param.nDim, c.expectedNDim) << "case: " << c.name;
    EXPECT_EQ(param.singleM, c.expectedSingleM) << "case: " << c.name;
    EXPECT_EQ(param.singleN, c.expectedSingleN) << "case: " << c.name;
    if (c.expectedResult) {
        EXPECT_EQ(param.basicBlock.baseK, c.expectedBaseK) << "case: " << c.name;
    }
}

INSTANTIATE_TEST_CASE_P(GetFallbackTiling, TestGetFallbackTiling, testing::ValuesIn(kFallbackTilingCases));

} // namespace matmul_v4
} // namespace optiling
