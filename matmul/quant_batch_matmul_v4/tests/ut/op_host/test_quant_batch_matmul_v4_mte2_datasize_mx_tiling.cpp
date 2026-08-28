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

class BasicBlockTilingMxAccessor : public QuantBatchMatmulV4BasicBlockTiling {
public:
    using QuantBatchMatmulV4BasicBlockTiling::QuantBatchMatmulV4BasicBlockTiling;

    void CallGetMte2DataSizeMx(BasicBlockParam& param, int64_t& mte2DataSize)
    {
        GetMte2DataSizeMx(param, mte2DataSize);
    }

    BasicBlockParam& MutableBasicBlockParam() { return basicBlockParam_; }
};

struct GetMte2DataSizeMxCase {
    std::string name;
    int64_t singleM;
    int64_t singleN;
    int64_t singleK;
    int64_t mDim;
    int64_t nDim;
    int64_t blockNum;
    int64_t baseM;
    int64_t baseN;
    int64_t baseK;
    int64_t stepM;
    int64_t stepN;
    int64_t stepKa;
    int64_t scaleFactor;
    int64_t groupSize;
    int64_t cacheLine;
    double hbmBW;
    double l2BW;
    int64_t aDtypeBits;
    int64_t bDtypeBits;
    int64_t expectedMte2DataSize;
    double expectedMte2BW;
};

class TestQuantBatchMatmulV4GetMte2DataSizeMx : public testing::TestWithParam<GetMte2DataSizeMxCase> {};

static const std::vector<GetMte2DataSizeMxCase> kCases = {
    {"L2NonZero_MultiLoop_BlockNumGtMDim",
     64,
     64,
     64,
     1,
     1,
     4,
     16,
     16,
     16,
     1,
     1,
     1,
     1,
     64,
     64,
     100.0,
     200.0,
     8,
     4,
     100736,
     175.08342602892102},
    {"AllHbm_L2Zero_SingleLoop_BlockEqDim",
     16,
     16,
     64,
     1,
     1,
     1,
     16,
     16,
     64,
     1,
     1,
     1,
     1,
     64,
     64,
     100.0,
     200.0,
     8,
     4,
     3584,
     100.0},
    {"ScaleSingleKGtCacheLine_MultiDim",
     32,
     32,
     128,
     2,
     2,
     4,
     16,
     16,
     16,
     1,
     1,
     1,
     1,
     1,
     64,
     100.0,
     200.0,
     8,
     4,
     212992,
     176.27118644067795},
    {"L2ZeroButMte2L2NonZero_BlockGtDim",
     64,
     64,
     32,
     1,
     2,
     4,
     32,
     32,
     32,
     1,
     1,
     1,
     1,
     64,
     64,
     100.0,
     200.0,
     8,
     4,
     67584,
     160.97560975609755},
    {"ScaleFactor2_KNotAlignedToGroup",
     48,
     48,
     100,
     1,
     1,
     2,
     16,
     16,
     16,
     1,
     1,
     1,
     2,
     64,
     64,
     120.0,
     300.0,
     8,
     4,
     53952,
     218.81894873458793},
    {"BlockEqDimButL2NonZero_InnerTermOnly",
     16,
     16,
     64,
     1,
     1,
     1,
     16,
     16,
     16,
     1,
     1,
     1,
     1,
     64,
     64,
     100.0,
     200.0,
     8,
     4,
     3680,
     101.3215859030837},
};

TEST_P(TestQuantBatchMatmulV4GetMte2DataSizeMx, ComputeMte2DataSizeAndBW)
{
    const auto& c = GetParam();

    BasicBlockTilingMxAccessor tiling;
    tiling.SetQuantType(true);
    tiling.SetDtypeBits(c.aDtypeBits, c.bDtypeBits, 32, 32);

    PlatformParam platform;
    platform.blockNum = c.blockNum;
    platform.cacheLine = c.cacheLine;
    platform.hbmBW = c.hbmBW;
    platform.l2BW = c.l2BW;
    tiling.SetPlatformParam(platform);

    auto& param = tiling.MutableBasicBlockParam();
    param.singleM = c.singleM;
    param.singleN = c.singleN;
    param.singleK = c.singleK;
    param.mDim = c.mDim;
    param.nDim = c.nDim;
    param.groupSize = c.groupSize;
    param.basicBlock.baseM = c.baseM;
    param.basicBlock.baseN = c.baseN;
    param.basicBlock.baseK = c.baseK;
    param.basicBlock.mte2BW = 0.0;
    param.l1Param.stepM = c.stepM;
    param.l1Param.stepN = c.stepN;
    param.l1Param.stepKa = c.stepKa;
    param.l1Param.scaleFactor = c.scaleFactor;

    int64_t mte2DataSize = -1;
    tiling.CallGetMte2DataSizeMx(param, mte2DataSize);

    EXPECT_EQ(mte2DataSize, c.expectedMte2DataSize) << "case: " << c.name;
    EXPECT_NEAR(param.basicBlock.mte2BW, c.expectedMte2BW, 1e-6) << "case: " << c.name;
}

INSTANTIATE_TEST_CASE_P(GetMte2DataSizeMx, TestQuantBatchMatmulV4GetMte2DataSizeMx, testing::ValuesIn(kCases));

} // namespace matmul_v4
} // namespace optiling
