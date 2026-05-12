/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quantize_infershape.cpp
 * \brief Quantize算子形状推导单元测试
 *
 * 测试覆盖:
 * 1. 正常输入: 多维张量形状推导
 * 2. 边界条件: 单元素张量
 * 3. 特殊场景: 不同维度数
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../../tests/ut/common/any_value.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class QuantizeInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "QuantizeInferShapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "QuantizeInferShapeTest TearDown" << std::endl;
    }
};

TEST_F(QuantizeInferShapeTest, infershape_4d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 3, 224, 224}, {1, 3, 224, 224}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape zero_points_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, &zero_points_shape})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 4);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 3);
    EXPECT_EQ(output->GetDim(2), 224);
    EXPECT_EQ(output->GetDim(3), 224);
}

TEST_F(QuantizeInferShapeTest, infershape_1d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1024}, {1024}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape zero_points_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, &zero_points_shape})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 1);
    EXPECT_EQ(output->GetDim(0), 1024);
}

TEST_F(QuantizeInferShapeTest, infershape_single_element_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1}, {1}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape zero_points_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, &zero_points_shape})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 1);
    EXPECT_EQ(output->GetDim(0), 1);
}

TEST_F(QuantizeInferShapeTest, infershape_2d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{128, 256}, {128, 256}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2);
    EXPECT_EQ(output->GetDim(0), 128);
    EXPECT_EQ(output->GetDim(1), 256);
}

TEST_F(QuantizeInferShapeTest, infershape_3d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{32, 64, 128}, {32, 64, 128}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 32);
    EXPECT_EQ(output->GetDim(1), 64);
    EXPECT_EQ(output->GetDim(2), 128);
}

TEST_F(QuantizeInferShapeTest, infershape_high_dim_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 8);
    for (int64_t i = 0; i < 8; i++) {
        EXPECT_EQ(output->GetDim(i), 2);
    }
}

TEST_F(QuantizeInferShapeTest, infershape_float16_input_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 16, 32}, {1, 16, 32}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 16);
    EXPECT_EQ(output->GetDim(2), 32);
}

TEST_F(QuantizeInferShapeTest, infershape_bfloat16_input_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 4);
    EXPECT_EQ(output->GetDim(1), 8);
    EXPECT_EQ(output->GetDim(2), 16);
}

TEST_F(QuantizeInferShapeTest, infershape_uint8_output_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{2, 4, 8}, {2, 4, 8}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.quint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 2);
    EXPECT_EQ(output->GetDim(1), 4);
    EXPECT_EQ(output->GetDim(2), 8);
}

TEST_F(QuantizeInferShapeTest, infershape_int32_output_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint32")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 8);
    EXPECT_EQ(output->GetDim(1), 16);
    EXPECT_EQ(output->GetDim(2), 32);
}

TEST_F(QuantizeInferShapeTest, infershape_without_zero_points_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 32, 64}, {1, 32, 64}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 0})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 32);
    EXPECT_EQ(output->GetDim(2), 64);
}

TEST_F(QuantizeInferShapeTest, infershape_large_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1024, 1024}, {1024, 1024}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2);
    EXPECT_EQ(output->GetDim(0), 1024);
    EXPECT_EQ(output->GetDim(1), 1024);
}

TEST_F(QuantizeInferShapeTest, infershape_per_channel_scales_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{64, 128, 128}, {64, 128, 128}};
    gert::StorageShape scales_shape = {{64}, {64}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 3);
    EXPECT_EQ(output->GetDim(0), 64);
    EXPECT_EQ(output->GetDim(1), 128);
    EXPECT_EQ(output->GetDim(2), 128);
}

TEST_F(QuantizeInferShapeTest, infershape_5d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 2, 4, 8, 16}, {1, 2, 4, 8, 16}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 5);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 2);
    EXPECT_EQ(output->GetDim(2), 4);
    EXPECT_EQ(output->GetDim(3), 8);
    EXPECT_EQ(output->GetDim(4), 16);
}

TEST_F(QuantizeInferShapeTest, infershape_6d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 6);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 2);
    EXPECT_EQ(output->GetDim(2), 3);
    EXPECT_EQ(output->GetDim(3), 4);
    EXPECT_EQ(output->GetDim(4), 5);
    EXPECT_EQ(output->GetDim(5), 6);
}

TEST_F(QuantizeInferShapeTest, infershape_7d_tensor_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 2, 2, 2, 2, 2, 2}, {1, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 7);
}

TEST_F(QuantizeInferShapeTest, infershape_with_zero_points_int8_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{16, 32}, {16, 32}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape zero_points_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, &zero_points_shape})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2);
    EXPECT_EQ(output->GetDim(0), 16);
    EXPECT_EQ(output->GetDim(1), 32);
}

TEST_F(QuantizeInferShapeTest, infershape_scales_float16_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{8, 16}, {8, 16}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2);
    EXPECT_EQ(output->GetDim(0), 8);
    EXPECT_EQ(output->GetDim(1), 16);
}

TEST_F(QuantizeInferShapeTest, infershape_batch_size_1_success) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Quantize")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{1, 3, 224, 224}, {1, 3, 224, 224}};
    gert::StorageShape scales_shape = {{1}, {1}};
    gert::StorageShape y_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"dtype", Ops::NN::AnyValue::CreateFrom<std::string>("torch.qint8")},
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                      })
                      .InputShapes({&x_shape, &scales_shape, nullptr})
                      .OutputShapes({&y_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 4);
    EXPECT_EQ(output->GetDim(0), 1);
    EXPECT_EQ(output->GetDim(1), 3);
    EXPECT_EQ(output->GetDim(2), 224);
    EXPECT_EQ(output->GetDim(3), 224);
}