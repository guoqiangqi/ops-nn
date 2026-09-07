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
#include "array_ops.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/gather_v2_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class GatherV2InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherV2InfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherV2InfershapeTest TearDown" << std::endl; }
};

TEST_F(GatherV2InfershapeTest, gather_v2_rt1_infershape_uses_const_axis)
{
    ge::op::GatherV2 op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("indices", create_desc({5, 6}, ge::DT_INT32));
    const int64_t axis = 1;
    ge::TensorDesc axis_desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_ND, ge::DT_INT64);
    ge::Tensor axis_tensor(axis_desc, reinterpret_cast<const uint8_t*>(&axis), sizeof(axis));
    ge::Operator axis_const("axis", "Const");
    axis_const.SetAttr("value", axis_tensor);
    op.SetInput("axis", axis_const);
    op.UpdateInputDesc("axis", axis_desc);
    op.SetAttr("batch_dims", static_cast<int64_t>(0));

    ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
    const auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetShape().GetDims(), std::vector<int64_t>({2, 5, 6, 4}));
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
}

TEST_F(GatherV2InfershapeTest, gather_v2_rt2_inferdatatype_copies_x_dtype)
{
    ge::op::GatherV2 op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4}, ge::DT_DOUBLE));
    op.UpdateInputDesc("indices", create_desc({5}, ge::DT_INT64));
    op.UpdateInputDesc("axis", create_desc({}, ge::DT_INT64));

    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_DOUBLE);
}

TEST_F(GatherV2InfershapeTest, gather_v2_rt2_infershape_uses_const_axis)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;
    int64_t axis = 1;
    gert::Shape input_x_shape = {2, 3, 4};
    gert::Shape input_indices_shape = {5, 6};
    gert::Shape input_axis_shape = {};
    gert::Shape output_shape = {};
    gert::StorageShape axis_storage_shape = {{}, {}};
    gert::StorageFormat axis_storage_format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Tensor axis_tensor(axis_storage_shape, axis_storage_format, gert::kOnHost, ge::DT_INT64, &axis);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, &input_axis_shape})
                      .OutputShapes({&output_shape})
                      .InputTensors({nullptr, nullptr, &axis_tensor})
                      .NodeAttrs({{"attr_batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_shape, gert::Shape({2, 5, 6, 4}));
}

TEST_F(GatherV2InfershapeTest, gather_v2_infershape_test_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;

    gert::Shape input_x_shape = {6, 7, 2};
    gert::Shape input_indices_shape = {9, 10, 2};
    gert::Shape input_axes_shape = {1};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, &input_axes_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"attr_batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(10)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
