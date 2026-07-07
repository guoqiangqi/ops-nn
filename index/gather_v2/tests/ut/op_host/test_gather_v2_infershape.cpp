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

TEST_F(GatherV2InfershapeTest, gather_v2_infershape_success_axis1)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;

    gert::Shape input_x_shape = {6, 7, 2};
    gert::Shape input_indices_shape = {9, 10, 2};
    gert::Shape output_shape = {};

    size_t total_size = 0;
    auto tensor_holder = gert::Tensor::CreateFollowing(1, ge::DT_INT32, total_size);
    auto axes_tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
    axes_tensor->MutableStorageShape().AppendDim(1);
    axes_tensor->MutableOriginShape().AppendDim(1);
    axes_tensor->SetOriginFormat(ge::FORMAT_ND);
    axes_tensor->SetStorageFormat(ge::FORMAT_ND);
    int32_t axis_val = 1;
    (void)memcpy_s(axes_tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), &axis_val, sizeof(int32_t));

    auto x_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_FLOAT, total_size);
    auto x_tensor = reinterpret_cast<gert::Tensor*>(x_tensor_holder.get());
    x_tensor->MutableStorageShape() = input_x_shape;
    x_tensor->MutableOriginShape() = input_x_shape;
    x_tensor->SetOriginFormat(ge::FORMAT_ND);
    x_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto idx_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_INT32, total_size);
    auto idx_tensor = reinterpret_cast<gert::Tensor*>(idx_tensor_holder.get());
    idx_tensor->MutableStorageShape() = input_indices_shape;
    idx_tensor->MutableOriginShape() = input_indices_shape;
    idx_tensor->SetOriginFormat(ge::FORMAT_ND);
    idx_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, axes_tensor})
                      .InputTensors({x_tensor, idx_tensor, axes_tensor})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(out->GetDimNum(), 5U);
    EXPECT_EQ(out->GetDim(0), 6);
    EXPECT_EQ(out->GetDim(1), 9);
    EXPECT_EQ(out->GetDim(2), 10);
    EXPECT_EQ(out->GetDim(3), 2);
    EXPECT_EQ(out->GetDim(4), 2);
}

TEST_F(GatherV2InfershapeTest, gather_v2_infershape_success_neg_axis)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;

    gert::Shape input_x_shape = {6, 7, 2};
    gert::Shape input_indices_shape = {3};
    gert::Shape output_shape = {};

    size_t total_size = 0;
    auto tensor_holder = gert::Tensor::CreateFollowing(1, ge::DT_INT32, total_size);
    auto axes_tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
    axes_tensor->MutableStorageShape().AppendDim(1);
    axes_tensor->MutableOriginShape().AppendDim(1);
    axes_tensor->SetOriginFormat(ge::FORMAT_ND);
    axes_tensor->SetStorageFormat(ge::FORMAT_ND);
    int32_t axis_val = -1;
    (void)memcpy_s(axes_tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), &axis_val, sizeof(int32_t));

    auto x_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_FLOAT, total_size);
    auto x_tensor = reinterpret_cast<gert::Tensor*>(x_tensor_holder.get());
    x_tensor->MutableStorageShape() = input_x_shape;
    x_tensor->MutableOriginShape() = input_x_shape;
    x_tensor->SetOriginFormat(ge::FORMAT_ND);
    x_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto idx_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_INT32, total_size);
    auto idx_tensor = reinterpret_cast<gert::Tensor*>(idx_tensor_holder.get());
    idx_tensor->MutableStorageShape() = input_indices_shape;
    idx_tensor->MutableOriginShape() = input_indices_shape;
    idx_tensor->SetOriginFormat(ge::FORMAT_ND);
    idx_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, axes_tensor})
                      .InputTensors({x_tensor, idx_tensor, axes_tensor})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(out->GetDimNum(), 3U);
    EXPECT_EQ(out->GetDim(0), 6);
    EXPECT_EQ(out->GetDim(1), 7);
    EXPECT_EQ(out->GetDim(2), 3);
}

TEST_F(GatherV2InfershapeTest, gather_v2_infershape_batch_dims)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;

    gert::Shape input_x_shape = {2, 3, 5};
    gert::Shape input_indices_shape = {2, 3, 2};
    gert::Shape output_shape = {};

    size_t total_size = 0;
    auto tensor_holder = gert::Tensor::CreateFollowing(1, ge::DT_INT32, total_size);
    auto axes_tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
    axes_tensor->MutableStorageShape().AppendDim(1);
    axes_tensor->MutableOriginShape().AppendDim(1);
    axes_tensor->SetOriginFormat(ge::FORMAT_ND);
    axes_tensor->SetStorageFormat(ge::FORMAT_ND);
    int32_t axis_val = 2;
    (void)memcpy_s(axes_tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), &axis_val, sizeof(int32_t));

    auto x_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_FLOAT, total_size);
    auto x_tensor = reinterpret_cast<gert::Tensor*>(x_tensor_holder.get());
    x_tensor->MutableStorageShape() = input_x_shape;
    x_tensor->MutableOriginShape() = input_x_shape;
    x_tensor->SetOriginFormat(ge::FORMAT_ND);
    x_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto idx_tensor_holder = gert::Tensor::CreateFollowing(0, ge::DT_INT32, total_size);
    auto idx_tensor = reinterpret_cast<gert::Tensor*>(idx_tensor_holder.get());
    idx_tensor->MutableStorageShape() = input_indices_shape;
    idx_tensor->MutableOriginShape() = input_indices_shape;
    idx_tensor->SetOriginFormat(ge::FORMAT_ND);
    idx_tensor->SetStorageFormat(ge::FORMAT_ND);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, axes_tensor})
                      .InputTensors({x_tensor, idx_tensor, axes_tensor})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(out->GetDimNum(), 4U);
    EXPECT_EQ(out->GetDim(0), 2);
    EXPECT_EQ(out->GetDim(1), 3);
    EXPECT_EQ(out->GetDim(2), 3);
    EXPECT_EQ(out->GetDim(3), 2);
}

TEST_F(GatherV2InfershapeTest, gather_v2_infershape_invalid_axis_size)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2")->infer_shape;

    gert::Shape input_x_shape = {6, 7, 2};
    gert::Shape input_indices_shape = {9, 10, 2};
    gert::Shape input_axes_shape = {0};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_x_shape, &input_indices_shape, &input_axes_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}