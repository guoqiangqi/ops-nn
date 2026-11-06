/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/max_pool3_d_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
class MaxPool3DUT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DUT Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPool3DUT Proto Test TearDown" << std::endl; }
};

static ge::graphStatus InferShapeValidWithDilation(const std::vector<int64_t>& input_dims,
                                                   const std::vector<int64_t>& ksize,
                                                   const std::vector<int64_t>& strides,
                                                   const std::vector<int64_t>& dilation, const std::string& data_format,
                                                   ge::Format input_format, std::vector<int64_t>& output_dims)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    gert::Shape input_shape;
    for (const auto dim : input_dims) {
        input_shape.AppendDim(dim);
    }
    gert::StorageShape x_shape;
    x_shape.MutableStorageShape() = input_shape;
    x_shape.MutableOriginShape() = input_shape;
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref = {&output_shapes[0]};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPool3D")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeInputTd(0, ge::DT_FLOAT, input_format, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto status = infer_shape_func(context);
    if (status == ge::GRAPH_SUCCESS) {
        const auto* output_shape = context->GetOutputShape(0);
        for (size_t i = 0; i < output_shape->GetDimNum(); ++i) {
            output_dims.push_back(output_shape->GetDim(i));
        }
    }
    return status;
}

TEST_F(MaxPool3DUT, InferShapeOk)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};

    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 3, 1, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 4, 2, 4})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({5, 2, 4, 5, 2})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== VALID Padding ========================

TEST_F(MaxPool3DUT, InferShapeValid)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 8, 8, 7}, {2, 2, 8, 8, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DUT, InferShapeValidUsesDilation)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 2, 2, 2}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 1, 4, 4, 4}));
}

TEST_F(MaxPool3DUT, InferShapeValidUnitDilationControl)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 1, 6, 6, 6}));
}

TEST_F(MaxPool3DUT, InferShapeValidAcceptsDilationShorthands)
{
    const std::vector<std::vector<int64_t>> dilations = {{1}, {1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}};
    for (const auto& dilation : dilations) {
        SCOPED_TRACE(::testing::Message() << "dilation size=" << dilation.size());
        std::vector<int64_t> output_dims;
        EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, dilation, "NCDHW",
                                              ge::FORMAT_NCDHW, output_dims),
                  ge::GRAPH_SUCCESS);
        EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 1, 6, 6, 6}));
    }
}

TEST_F(MaxPool3DUT, InferShapeValidMapsDhwDilation)
{
    const std::vector<std::vector<int64_t>> dilations = {{1, 2, 3}, {1, 1, 1, 2, 3}};
    for (const auto& dilation : dilations) {
        SCOPED_TRACE(::testing::Message() << "dilation size=" << dilation.size());
        std::vector<int64_t> output_dims;
        EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, dilation, "NCDHW",
                                              ge::FORMAT_NCDHW, output_dims),
                  ge::GRAPH_SUCCESS);
        EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 1, 6, 4, 2}));
    }
}

TEST_F(MaxPool3DUT, InferShapeValidRejectsNonPositiveDilation)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 0, 1, 1}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeValidRejectsNonPositiveKsize)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 0, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeValidRejectsOverflowingEffectiveKernel)
{
    std::vector<int64_t> output_dims;
    const auto max_dilation = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, max_dilation, 1, 1},
                                          "NCDHW", ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeValidNdhwcUsesDilation)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 8, 10, 12, 1}, {1, 3, 3, 3, 1}, {1, 1, 1, 1, 1}, {1, 2, 1, 2, 1}, "NDHWC",
                                          ge::FORMAT_NDHWC, output_dims),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 4, 8, 8, 1}));
}

TEST_F(MaxPool3DUT, InferShapeValidDilatedStrideUsesFloorAtBoundary)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 5, 11, 10}, {1, 1, 3, 3, 3}, {1, 1, 3, 4, 3}, {1, 1, 2, 2, 2}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_dims, (std::vector<int64_t>{1, 1, 1, 2, 2}));
}

TEST_F(MaxPool3DUT, InferShapeValidRejectsDilatedKernelLargerThanInput)
{
    std::vector<int64_t> output_dims;
    EXPECT_EQ(InferShapeValidWithDilation({1, 1, 8, 4, 8}, {1, 1, 3, 3, 3}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "NCDHW",
                                          ge::FORMAT_NCDHW, output_dims),
              ge::GRAPH_FAILED);
}

// ======================== CALCULATED Padding ========================

TEST_F(MaxPool3DUT, InferShapeCalculated)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 8, 8, 7}, {2, 2, 8, 8, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DUT, InferShapeCalculatedCeilMode)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 7, 7, 7}, {2, 2, 7, 7, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 3, 3, 3})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== NDHWC Format ========================

TEST_F(MaxPool3DUT, InferShapeNdhwc)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 8, 8, 7, 2}, {2, 8, 8, 7, 2}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 2, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 2, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NDHWC")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== Unknown Shape / Unknown Rank ========================

TEST_F(MaxPool3DUT, InferShapeUnknownRank)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{-2}, {}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DUT, InferShapeUnknownShape)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, -1, -1, 8, 7}, {}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== Failure Cases ========================

TEST_F(MaxPool3DUT, InferShapeFailInvalidPadding)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("INVALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailValidKsizeLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailValidStridesLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedPadsLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailSAMEStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ======================== InferDataType ========================

TEST_F(MaxPool3DUT, InferDataTypeFP16)
{
    auto infer_dtype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_datatype;
    ASSERT_NE(infer_dtype_func, nullptr);

    ge::DataType input_dtype = ge::DT_FLOAT16;
    ge::DataType output_dtype = ge::DT_UNDEFINED;

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .InputDataTypes({&input_dtype})
                      .OutputDataTypes({&output_dtype})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(infer_dtype_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(MaxPool3DUT, InferDataTypeBF16)
{
    auto infer_dtype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_datatype;

    ge::DataType input_dtype = ge::DT_BF16;
    ge::DataType output_dtype = ge::DT_UNDEFINED;

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .InputDataTypes({&input_dtype})
                      .OutputDataTypes({&output_dtype})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(infer_dtype_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

} // namespace
