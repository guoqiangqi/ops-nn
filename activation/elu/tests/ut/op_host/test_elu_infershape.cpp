/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_elu_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/elu_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class EluProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "elu Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "elu Proto Test TearDown" << std::endl; }
};

TEST_F(EluProtoTest, elu_rt1_infershape_copies_input_desc)
{
    ge::op::Elu op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4}, ge::DT_FLOAT16));

    ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
    const auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetShape().GetDims(), std::vector<int64_t>({2, 3, 4}));
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
}

TEST_F(EluProtoTest, elu_rt2_inferdatatype_copies_input_dtype)
{
    ge::op::Elu op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4}, ge::DT_BF16));

    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_BF16);
}

TEST_F(EluProtoTest, elu_infershape_diff_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Elu")->infer_shape;

    gert::Shape input_shape_0 = {4, 3, 4};
    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_0})
                      .OutputShapes({&output_shape_0})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), input_shape_0);
}

TEST_F(EluProtoTest, elu_infershape_same_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Elu")->infer_shape;

    gert::Shape input_shape_0 = {1, 3, 4};
    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_0})
                      .OutputShapes({&output_shape_0})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), input_shape_0);
}
