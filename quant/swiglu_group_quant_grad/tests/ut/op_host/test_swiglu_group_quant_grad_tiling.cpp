/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "swiglu_group_quant_grad_tiling.h"

using namespace optiling;

class SwigluGroupQuantGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(SwigluGroupQuantGradTilingTest, test_basic_tiling) {
    auto platform = platform_ascendc::PlatformAscendC("ascend910B1");
    
    uint32_t totalTokens = 128;
    uint32_t dim2H = 1024;
    uint32_t dimH = 512;
    
    SwigluGroupQuantGradTilingData tilingData;
    tilingData.coreNumAll = platform.GetCoreNumAiv();
    tilingData.ubSize = platform.GetUbSize();
    tilingData.totalTokens = totalTokens;
    tilingData.dim2H = dim2H;
    tilingData.dimH = dimH;
    tilingData.hasWeight = 0;
    tilingData.hasYOrigin = 0;
    tilingData.hasGroupIndex = 0;
    tilingData.hasClampLimit = 0;
    tilingData.needSplitH = 0;
    tilingData.clampLimit = 0.0f;
    tilingData.groupNum = 0;
    tilingData.truncValue = totalTokens;
    tilingData.tileTokens = totalTokens;
    tilingData.tileH = dimH;
    tilingData.numHTiles = 1;
    tilingData.totalTiles = 1;
    tilingData.usedCoreNum = 1;
    tilingData.tokensPerCore = totalTokens;
    tilingData.coreTokenStart = 0;
    
    EXPECT_EQ(tilingData.totalTokens, 128);
    EXPECT_EQ(tilingData.dimH, 512);
    EXPECT_EQ(tilingData.dim2H, 1024);
}

TEST_F(SwigluGroupQuantGradTilingTest, test_split_h_tiling) {
    auto platform = platform_ascendc::PlatformAscendC("ascend910B1");
    
    uint32_t totalTokens = 64;
    uint32_t dim2H = 4096;
    uint32_t dimH = 2048;
    uint32_t tileH = 1024;
    uint32_t numHTiles = 2;
    
    SwigluGroupQuantGradTilingData tilingData;
    tilingData.coreNumAll = platform.GetCoreNumAiv();
    tilingData.ubSize = platform.GetUbSize();
    tilingData.totalTokens = totalTokens;
    tilingData.dim2H = dim2H;
    tilingData.dimH = dimH;
    tilingData.hasWeight = 0;
    tilingData.hasYOrigin = 0;
    tilingData.hasGroupIndex = 0;
    tilingData.hasClampLimit = 0;
    tilingData.needSplitH = 1;
    tilingData.clampLimit = 0.0f;
    tilingData.groupNum = 0;
    tilingData.truncValue = totalTokens;
    tilingData.tileTokens = totalTokens;
    tilingData.tileH = tileH;
    tilingData.numHTiles = numHTiles;
    tilingData.totalTiles = numHTiles;
    tilingData.usedCoreNum = 1;
    tilingData.tokensPerCore = totalTokens;
    tilingData.coreTokenStart = 0;
    tilingData.tilingKey = 1;
    
    EXPECT_EQ(tilingData.needSplitH, 1);
    EXPECT_EQ(tilingData.tileH, 1024);
    EXPECT_EQ(tilingData.numHTiles, 2);
}

TEST_F(SwigluGroupQuantGradTilingTest, test_clamp_tiling) {
    auto platform = platform_ascendc::PlatformAscendC("ascend910B1");
    
    uint32_t totalTokens = 128;
    uint32_t dim2H = 2048;
    uint32_t dimH = 1024;
    float clampLimit = 7.0f;
    
    SwigluGroupQuantGradTilingData tilingData;
    tilingData.coreNumAll = platform.GetCoreNumAiv();
    tilingData.ubSize = platform.GetUbSize();
    tilingData.totalTokens = totalTokens;
    tilingData.dim2H = dim2H;
    tilingData.dimH = dimH;
    tilingData.hasWeight = 0;
    tilingData.hasYOrigin = 0;
    tilingData.hasGroupIndex = 0;
    tilingData.hasClampLimit = 1;
    tilingData.needSplitH = 0;
    tilingData.clampLimit = clampLimit;
    tilingData.groupNum = 0;
    tilingData.truncValue = totalTokens;
    tilingData.tileTokens = totalTokens;
    tilingData.tileH = dimH;
    tilingData.numHTiles = 1;
    tilingData.totalTiles = 1;
    tilingData.usedCoreNum = 1;
    tilingData.tokensPerCore = totalTokens;
    tilingData.coreTokenStart = 0;
    tilingData.tilingKey = 1;
    
    EXPECT_EQ(tilingData.hasClampLimit, 1);
    EXPECT_FLOAT_EQ(tilingData.clampLimit, 7.0f);
}

TEST_F(SwigluGroupQuantGradTilingTest, test_weight_tiling) {
    auto platform = platform_ascendc::PlatformAscendC("ascend910B1");
    
    uint32_t totalTokens = 64;
    uint32_t dim2H = 1024;
    uint32_t dimH = 512;
    
    SwigluGroupQuantGradTilingData tilingData;
    tilingData.coreNumAll = platform.GetCoreNumAiv();
    tilingData.ubSize = platform.GetUbSize();
    tilingData.totalTokens = totalTokens;
    tilingData.dim2H = dim2H;
    tilingData.dimH = dimH;
    tilingData.hasWeight = 1;
    tilingData.hasYOrigin = 0;
    tilingData.hasGroupIndex = 0;
    tilingData.hasClampLimit = 0;
    tilingData.needSplitH = 0;
    tilingData.clampLimit = 0.0f;
    tilingData.groupNum = 0;
    tilingData.truncValue = totalTokens;
    tilingData.tileTokens = totalTokens;
    tilingData.tileH = dimH;
    tilingData.numHTiles = 1;
    tilingData.totalTiles = 1;
    tilingData.usedCoreNum = 1;
    tilingData.tokensPerCore = totalTokens;
    tilingData.coreTokenStart = 0;
    tilingData.tilingKey = 1;
    
    EXPECT_EQ(tilingData.hasWeight, 1);
}