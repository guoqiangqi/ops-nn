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
#include "ut_op_common.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../op_graph/clipped_swiglu_proto.h"

class ClippedSwigluTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClippedSwigluTest Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ClippedSwigluTest Proto Test TearDown" << std::endl; }
};

// InferShape now reads platform info (SoC-gated Ascend950 group_index<=8192 check); set it so the
// PlatformInfoManager call succeeds. Existing shape tests carry no group_index, so the A5 check is skipped.
static void SetClippedSwigluPlatform950()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_legal_input)
{
    SetClippedSwigluPlatform950();
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_dynamic_input)
{
    SetClippedSwigluPlatform950();
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({-1, -1}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_illegal_input)
{
    SetClippedSwigluPlatform950();
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({1, 3}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

// A5 (Ascend950) SoC-gated: group_index element count <= 8192.
TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_group_index_8192_ok)
{
    SetClippedSwigluPlatform950();
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({8192}, ge::DT_INT64));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_group_index_over_8192_fail)
{
    SetClippedSwigluPlatform950();
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({8193}, ge::DT_INT64));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref})
                                  .OutputDataTypes({&output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
    }
}
