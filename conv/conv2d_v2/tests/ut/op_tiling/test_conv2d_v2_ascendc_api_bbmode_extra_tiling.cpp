/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv2d_v2_ascendc_api_bbmode_extra_tiling.cpp
 * \brief conv_api_tiling_algorithm_BBmode.cpp 分支补测：与现有 api_tiling 用例(默认路径)互补，
 *        通过 enableInnerBatch/useStrictAdjustM/channelWiseCoeff/hasBias 的字段组合驱动
 *        AdjustM/AdjustN 的各分支。样板复刻 test_algo_BB_GetTiling_weight_nhwc_960DT。
 */

#include <gtest/gtest.h>

#include <memory>

#include "../../../op_host/op_tiling/conv2d_v2_tiling.h"
#include "test_conv2d_v2_ascendc_utils_tiling.h"
#include "../../../op_host/op_tiling/arch35/conv2d_v2_api_tiling.h"

using namespace conv_tiling;
using namespace optiling;

namespace {
PlatformInfo SetPlatFormInfoBB()
{
    PlatformInfo platformInfo;
    platformInfo.npuArch = NpuArch::DAV_9201;
    platformInfo.l1Size = conv_tiling_utils::MEM_SIZE_512K;
    platformInfo.l0ASize = conv_tiling_utils::MEM_SIZE_64K;
    platformInfo.l0BSize = conv_tiling_utils::MEM_SIZE_64K;
    platformInfo.l0CSize = conv_tiling_utils::MEM_SIZE_512K;
    platformInfo.ubSize = conv_tiling_utils::MEM_SIZE_256K;
    platformInfo.btSize = conv_tiling_utils::MEM_SIZE_4K;
    platformInfo.fbSize = conv_tiling_utils::MEM_SIZE_4K;
    return platformInfo;
}

// 样板字段装配(复刻上游960DT用例)，变化项由调用方覆写
void SetupBbCase(Conv2dTiling& testTiling, Conv2DBasicBlockInfo& bbInfo)
{
    testTiling.SetWeightType(TPosition::GM, ConvFormat::NCHW, ConvDtype::FLOAT16);
    testTiling.SetFmapType(TPosition::GM, ConvFormat::NCHW, ConvDtype::FLOAT16);
    testTiling.SetOutputType(TPosition::CO1, ConvFormat::NCHW, ConvDtype::FLOAT16);
    testTiling.SetBiasType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT16);
    testTiling.InferCubeInfo();
    testTiling.shapeInfo.orgCo = 128;
    testTiling.shapeInfo.orgHi = 256;
    testTiling.shapeInfo.orgWi = 256;
    testTiling.shapeInfo.orgCi = 32;
    testTiling.shapeInfo.singleCi = 32;
    testTiling.shapeInfo.orgkH = 3;
    testTiling.shapeInfo.orgkW = 3;
    testTiling.shapeInfo.enlarge = 2;
    testTiling.shapeInfo.orgHo = 16;
    testTiling.shapeInfo.orgWo = 16;
    testTiling.shapeInfo.singlekH = 3;
    testTiling.shapeInfo.singlekW = 3;
    testTiling.attrInfo.dilationH = 1;
    testTiling.attrInfo.dilationW = 1;
    testTiling.attrInfo.padLeft = 1;
    testTiling.attrInfo.padRight = 1;
    testTiling.attrInfo.padTop = 1;
    testTiling.attrInfo.padBottom = 1;
    testTiling.attrInfo.strideH = 1;
    testTiling.attrInfo.strideW = 1;
    testTiling.attrInfo.groups = 1;
    testTiling.optGroupFlag = false;
    testTiling.shapeInfo.singleM = 256 * 256 / 4;
    testTiling.shapeInfo.singleCo = 64;

    bbInfo.fDim = 8;
    bbInfo.mDim = 4;
    bbInfo.nDim = 2;
    bbInfo.batchDim = 1;
    bbInfo.groupDim = 1;
    bbInfo.aicoreNum = 32;
    bbInfo.mIn = 3 * 1024;
    bbInfo.mTile = 256;
    bbInfo.nTile = 256;
    bbInfo.mCut = 1;
    bbInfo.nCut = 1;
    bbInfo.batch = 4;
    bbInfo.doCut = 1;
    bbInfo.iterateMNOrder = conv_tiling::IterateMNOrder::ITER_M_FST;
    bbInfo.useStrictAdjustM = true;
}
} // namespace

class TestConv2dBBmodeExtra : public testing::Test {
protected:
    void SetUp() {}
    void TearDown() {}
};

// enableInnerBatch=true：AdjustM的innerBatch换算分支
TEST_F(TestConv2dBBmodeExtra, bb_inner_batch_case)
{
    Conv2dTiling testTiling(SetPlatFormInfoBB());
    Conv2DBasicBlockInfo bbInfo;
    SetupBbCase(testTiling, bbInfo);
    testTiling.enableInnerBatch = true;
    testTiling.innerBatch = 2;
    bbInfo.batch = 8;
    Conv2DTilingData tilingData;
    auto apiStrategy = std::make_shared<conv_tiling::ConvAPIStrategy>();
    bool ret = testTiling.GetTiling(bbInfo, tilingData, apiStrategy);
    EXPECT_EQ(ret, true);
}

// useStrictAdjustM=false：AdjustM/AdjustN的宽松比较分支
TEST_F(TestConv2dBBmodeExtra, bb_non_strict_adjust_case)
{
    Conv2dTiling testTiling(SetPlatFormInfoBB());
    Conv2DBasicBlockInfo bbInfo;
    SetupBbCase(testTiling, bbInfo);
    bbInfo.useStrictAdjustM = false;
    Conv2DTilingData tilingData;
    auto apiStrategy = std::make_shared<conv_tiling::ConvAPIStrategy>();
    bool ret = testTiling.GetTiling(bbInfo, tilingData, apiStrategy);
    EXPECT_EQ(ret, true);
}

// channelWiseCoeff>0且hasBias：AdjustN的fixpipe/bias表上限分支
TEST_F(TestConv2dBBmodeExtra, bb_channelwise_bias_case)
{
    Conv2dTiling testTiling(SetPlatFormInfoBB());
    Conv2DBasicBlockInfo bbInfo;
    SetupBbCase(testTiling, bbInfo);
    testTiling.shapeInfo.channelWiseCoeff = 2;
    testTiling.hasBias = true;
    Conv2DTilingData tilingData;
    auto apiStrategy = std::make_shared<conv_tiling::ConvAPIStrategy>();
    bool ret = testTiling.GetTiling(bbInfo, tilingData, apiStrategy);
    EXPECT_EQ(ret, true);
}

// nDim切分较多：AdjustN的nActive调整与fb/bt上限联合分支
TEST_F(TestConv2dBBmodeExtra, bb_large_ndim_case)
{
    Conv2dTiling testTiling(SetPlatFormInfoBB());
    Conv2DBasicBlockInfo bbInfo;
    SetupBbCase(testTiling, bbInfo);
    bbInfo.nDim = 8;
    bbInfo.nCut = 8;
    bbInfo.nTile = 16;
    testTiling.shapeInfo.channelWiseCoeff = 1;
    testTiling.hasBias = true;
    Conv2DTilingData tilingData;
    auto apiStrategy = std::make_shared<conv_tiling::ConvAPIStrategy>();
    bool ret = testTiling.GetTiling(bbInfo, tilingData, apiStrategy);
    EXPECT_EQ(ret, true);
}
