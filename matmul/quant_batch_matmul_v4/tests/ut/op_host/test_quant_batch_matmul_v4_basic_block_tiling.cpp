/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "log/log.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_basic_block_tiling.h"

using namespace optiling::matmul_v4;

namespace {
PlatformParam GetV100PlatformParam()
{
    PlatformParam param;
    param.blockNum = 32;
    param.aicNum = 32;
    param.ubSize = 196352;
    param.l1Size = 524032;
    param.l0aSize = 65536;
    param.l0bSize = 65536;
    param.l0cSize = 262144;
    param.cacheLine = 256;
    param.minCacheLine = 128;
    param.frequency = 1.6;
    param.hbmBW = 1.6;
    param.l2BW = 5.4;
    return param;
}
} // namespace

class TestQuantBatchMatmulV4BasicBlockTiling : public ::testing::Test {
protected:
    void SetUp() override { platformParam_ = GetV100PlatformParam(); }

    PlatformParam platformParam_;
};

// Cover GetMte2DataSizeMx (isMxType=true) and GetNdBasicBlockBaseKSolution (weightNzFlag=false)
TEST_F(TestQuantBatchMatmulV4BasicBlockTiling, MxTypeNdFormatWithSolution)
{
    QuantBatchMatmulV4BasicBlockTiling tiling;
    tiling.SetPlatformParam(platformParam_);
    tiling.SetShape(256, 256, 256, 32);                             // m, n, k, groupSize
    tiling.SetAttr("QuantBatchMatmulV4", false, true, true, false); // ND format, transB=true
    tiling.SetQuantType(true);                                      // MX type
    tiling.SetDtypeBits(8, 4, 16, 64);                              // FP8, FP4, BF16, FP64

    bool ret = tiling.GetBasicBlockTiling();
    EXPECT_TRUE(ret);

    const auto& result = tiling.GetTilingResult();
    EXPECT_GT(result.basicBlock.baseM, 0);
    EXPECT_GT(result.basicBlock.baseN, 0);
    EXPECT_GT(result.basicBlock.baseK, 0);
    EXPECT_GT(result.basicBlock.mte2BW, 0.0);
}

// Cover GetNdBasicBlockBaseKSolution (no solution) + GetFallbackTiling + GetFallbackBaseK (ND branch)
TEST_F(TestQuantBatchMatmulV4BasicBlockTiling, FallbackNdFormat)
{
    PlatformParam smallL1Param = platformParam_;
    smallL1Param.l1Size = 0; // Force all L1 tiling checks to fail -> fallback

    QuantBatchMatmulV4BasicBlockTiling tiling;
    tiling.SetPlatformParam(smallL1Param);
    tiling.SetShape(256, 256, 256, 32);
    tiling.SetAttr("QuantBatchMatmulV4", false, true, true, false); // ND format
    tiling.SetQuantType(false);                                     // non-MX
    tiling.SetDtypeBits(8, 4, 16, 64);

    bool ret = tiling.GetBasicBlockTiling();
    EXPECT_FALSE(ret); // Validation fails due to l1Size=0

    const auto& result = tiling.GetTilingResult();
    EXPECT_GT(result.basicBlock.baseM, 0);
    EXPECT_GT(result.basicBlock.baseN, 0);
    EXPECT_GT(result.basicBlock.baseK, 0);
}

// Cover GetFallbackTiling (MX branch) + GetFallbackBaseK (ND branch, MX type)
TEST_F(TestQuantBatchMatmulV4BasicBlockTiling, FallbackMxTypeNdFormat)
{
    PlatformParam smallL1Param = platformParam_;
    smallL1Param.l1Size = 0;

    QuantBatchMatmulV4BasicBlockTiling tiling;
    tiling.SetPlatformParam(smallL1Param);
    tiling.SetShape(256, 256, 256, 32);
    tiling.SetAttr("QuantBatchMatmulV4", false, true, true, false); // ND format
    tiling.SetQuantType(true);                                      // MX type
    tiling.SetDtypeBits(8, 4, 16, 64);

    bool ret = tiling.GetBasicBlockTiling();
    EXPECT_FALSE(ret);

    const auto& result = tiling.GetTilingResult();
    EXPECT_GT(result.basicBlock.baseK, 0);
}

// Cover GetFallbackBaseK (NZ branch, transB=true)
TEST_F(TestQuantBatchMatmulV4BasicBlockTiling, FallbackNzTransB)
{
    PlatformParam smallL1Param = platformParam_;
    smallL1Param.l1Size = 0;

    QuantBatchMatmulV4BasicBlockTiling tiling;
    tiling.SetPlatformParam(smallL1Param);
    tiling.SetShape(256, 256, 256, 32);
    tiling.SetAttr("QuantBatchMatmulV4", false, true, true, true); // NZ format, transB=true
    tiling.SetQuantType(false);
    tiling.SetDtypeBits(8, 4, 16, 64);

    bool ret = tiling.GetBasicBlockTiling();
    EXPECT_FALSE(ret);

    const auto& result = tiling.GetTilingResult();
    EXPECT_GT(result.basicBlock.baseK, 0);
}

// Cover GetFallbackBaseK (NZ branch, transB=false)
TEST_F(TestQuantBatchMatmulV4BasicBlockTiling, FallbackNzNoTransB)
{
    PlatformParam smallL1Param = platformParam_;
    smallL1Param.l1Size = 0;

    QuantBatchMatmulV4BasicBlockTiling tiling;
    tiling.SetPlatformParam(smallL1Param);
    tiling.SetShape(256, 256, 256, 32);
    tiling.SetAttr("QuantBatchMatmulV4", false, false, true, true); // NZ format, transB=false
    tiling.SetQuantType(false);
    tiling.SetDtypeBits(8, 4, 16, 64);

    bool ret = tiling.GetBasicBlockTiling();
    EXPECT_FALSE(ret);

    const auto& result = tiling.GetTilingResult();
    EXPECT_GT(result.basicBlock.baseK, 0);
}
