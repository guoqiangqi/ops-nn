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
 * \file test_dequant_swiglu_quant_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/dequant_swiglu_quant_proto.h"
#include "runtime/infer_shape_range_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

class DequantSwigluQuant : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DequantSwigluQuant Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DequantSwigluQuant Proto Test TearDown" << std::endl; }
};

TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 128}, {32, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto output1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    ASSERT_EQ(Ops::Base::ToString(*output0), "[32, 64]");
    ASSERT_EQ(Ops::Base::ToString(*output1), "[32]");
}

TEST_F(DequantSwigluQuant, DequantSwigluQuant_inferdtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType input_0 = ge::DT_BF16;
    ge::DataType output_0 = ge::DT_BF16;
    ge::DataType output_1 = ge::DT_BF16;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(7)
                              .NodeIoNum(7, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({})
                              .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_0, &input_0, &input_0, &input_0, &input_0, &input_0, &input_0})
                              .OutputDataTypes({&output_0, &output_1})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// activate_dim显式指定非尾轴（axis 0）时，输出y的第0维减半，scale为y去除尾轴后的shape
TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape_activate_dim_axis0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({
                          {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                          {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                      })
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto output1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    ASSERT_EQ(Ops::Base::ToString(*output0), "[2, 8, 128]");
    ASSERT_EQ(Ops::Base::ToString(*output1), "[2, 8]");
}

// activate_dim支持负数索引（-2表示倒数第二维）
TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape_activate_dim_negative_index)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({
                          {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                          {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-2)},
                      })
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto output1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    ASSERT_EQ(Ops::Base::ToString(*output0), "[4, 4, 128]");
    ASSERT_EQ(Ops::Base::ToString(*output1), "[4, 4]");
}

// activate_dim越界（大于等于x的维数）时InferShape返回失败
TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape_activate_dim_out_of_range)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 128}, {32, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({
                          {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                          {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                      })
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 动态Shape：未知维度（-1）传播到输出y的对应维度
TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape_dynamic_shape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{2, -1}, {2, -1}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto output1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    ASSERT_EQ(Ops::Base::ToString(*output0), "[2, -1]");
    ASSERT_EQ(Ops::Base::ToString(*output1), "[2]");
}

// 动态Rank（-2）：输出y与输入x保持一致的动态Rank，InferShape直接返回成功
TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape_unknown_rank)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = {-2};
    gert::Shape out0Shape = {};
    gert::Shape out1Shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);

    gert::Shape expectedShape = {-2};
    ASSERT_EQ(Ops::Base::ToString(*output0), Ops::Base::ToString(expectedShape));
}

// dst_type=34（HIFLOAT8）时InferDataType输出y为HIFLOAT8
TEST_F(DequantSwigluQuant, DequantSwigluQuant_inferdtype_dst_type_hifloat8)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType input_0 = ge::DT_BF16;
    ge::DataType output_0 = ge::DT_BF16;
    ge::DataType output_1 = ge::DT_BF16;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(7)
                              .NodeIoNum(7, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)},
                              })
                              .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_0, &input_0, &input_0, &input_0, &input_0, &input_0, &input_0})
                              .OutputDataTypes({&output_0, &output_1})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_HIFLOAT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// dst_type为不支持的取值时InferDataType返回失败
TEST_F(DequantSwigluQuant, DequantSwigluQuant_inferdtype_dst_type_illegal)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType input_0 = ge::DT_BF16;
    ge::DataType output_0 = ge::DT_BF16;
    ge::DataType output_1 = ge::DT_BF16;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(7)
                              .NodeIoNum(7, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(999)},
                              })
                              .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_0, &input_0, &input_0, &input_0, &input_0, &input_0, &input_0})
                              .OutputDataTypes({&output_0, &output_1})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
}
