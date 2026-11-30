/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "ut_op_common.h"
#include "../../../op_graph/add_rms_norm_dynamic_quant_v2_proto.h"

namespace {
class GeAscend950RankScope {
public:
    GeAscend950RankScope()
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        savedLegacy_ = manager.opti_compilation_info_;
        savedOptions_ = manager.opti_compilation_infos_;
        fe::PlatformInfo platformInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        manager.platform_info_map_[kKey] = platformInfo;
        fe::OptionalInfo optiInfo;
        optiInfo.soc_version = kKey;
        manager.SetOptionalCompilationInfo(optiInfo);
    }

    ~GeAscend950RankScope()
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        manager.opti_compilation_info_ = savedLegacy_;
        manager.opti_compilation_infos_ = savedOptions_;
        manager.platform_info_map_.erase(kKey);
    }

private:
    static constexpr const char* kKey = "AddRmsNormDynamicQuantV2RankUt";
    fe::OptionalInfo savedLegacy_;
    fe::OptionalInfos savedOptions_;
};

// x1/x2 share the rank; every dim is 2 except the last one, which is 64 so that gamma/smooth scales are [64].
static ge::op::AddRmsNormDynamicQuantV2 BuildRankOp(std::initializer_list<int64_t> xShape)
{
    ge::op::AddRmsNormDynamicQuantV2 op;
    op.UpdateInputDesc("x1", create_desc(xShape, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc(xShape, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("smooth_scale1", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("smooth_scale2", create_desc({64}, ge::DT_FLOAT16));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    std::vector<bool> outMask = {true, true, true, true};
    op.SetAttr("output_mask", outMask);
    op.SetAttr("dst_type", 2);
    return op;
}

static ge::graphStatus InferRank(std::initializer_list<int64_t> xShape)
{
    auto op = BuildRankOp(xShape);
    Runtime2TestParam param{{"epsilon", "output_mask", "dst_type"}, {}, {}};
    return InferShapeTest(op, param);
}
} // namespace

class AddRmsNormDynamicQuantV2InfershapeRank : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormDynamicQuantV2 Infershape Rank Test SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "AddRmsNormDynamicQuantV2 Infershape Rank Test TearDown" << std::endl;
    }
};

// On Ascend 950 the Regbase shape inference rejects a known rank outside [2, 8] for x1 or x2,
// matching the arch35 tiling; rank 2 and 8 stay accepted and an unknown rank is deferred.
TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseRank1Rejected)
{
    GeAscend950RankScope scope;
    EXPECT_EQ(InferRank({64}), ge::GRAPH_FAILED);
}

TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseRank2Accepted)
{
    GeAscend950RankScope scope;
    auto op = BuildRankOp({2, 64});
    Runtime2TestParam param{{"epsilon", "output_mask", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    std::vector<int64_t> expectedYShape = {2, 64};
    std::vector<int64_t> expectedScaleShape = {2};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(op.GetOutputDesc(4).GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(op.GetOutputDesc(5).GetShape().GetDims(), expectedScaleShape);
}

TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseRank8Accepted)
{
    GeAscend950RankScope scope;
    EXPECT_EQ(InferRank({2, 2, 2, 2, 2, 2, 2, 64}), ge::GRAPH_SUCCESS);
}

TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseRank9Rejected)
{
    GeAscend950RankScope scope;
    EXPECT_EQ(InferRank({2, 2, 2, 2, 2, 2, 2, 2, 64}), ge::GRAPH_FAILED);
}

TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseRank10Rejected)
{
    GeAscend950RankScope scope;
    EXPECT_EQ(InferRank({2, 2, 2, 2, 2, 2, 2, 2, 2, 64}), ge::GRAPH_FAILED);
}

TEST_F(AddRmsNormDynamicQuantV2InfershapeRank, RegbaseUnknownRankDeferred)
{
    GeAscend950RankScope scope;
    EXPECT_EQ(InferRank({-2}), ge::GRAPH_SUCCESS);
}
