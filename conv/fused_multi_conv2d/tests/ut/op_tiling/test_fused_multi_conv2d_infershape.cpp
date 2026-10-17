/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include <limits>
#include "infer_shape_context_faker.h"
#include "infer_datatype_context_faker.h"
#include "op_impl_registry.h"

namespace {
gert::Shape Shape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    for (int64_t d : dims) { shape.AppendDim(d); }
    return shape;
}

ge::graphStatus Infer(const std::vector<int64_t>& logical1, const std::vector<int64_t>& logical2,
                      ge::Format origin, gert::Shape& output, bool omitGeometryAttrs = false,
                      const std::vector<int64_t>& strides = {1, 1, 2, 2},
                      const std::vector<int64_t>& pads = {0, 0, 1, 1, 1, 1, 0, 0})
{
    auto x = Shape({1, 32, 20, 30});
    auto f1 = Shape(logical1);
    auto f2 = Shape(logical2);
    auto placeholder = Shape({1});
    std::vector<gert::Shape*> inputs{&x, &f1, &f2, &placeholder, &placeholder,
                                    &placeholder, &placeholder, &placeholder, &placeholder};
    gert::InferShapeContextFaker faker;
    faker.SetOpType("FusedMultiConv2d")
        .NodeIoNum(9, 1)
        .IrInstanceNum({1, 2, 2, 2, 2}, {1})
        .InputShapes(inputs)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"bias_mask", Ops::NN::AnyValue::CreateFrom<std::vector<bool>>({true, true})},
        {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}};
    if (!omitGeometryAttrs) {
        attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides));
        attrs.emplace_back("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads));
    }
    faker.NodeAttrs(attrs);
    for (int i = 0; i < 9; ++i) {
        const ge::Format fmt = i == 0 ? ge::FORMAT_NCHW : (i <= 2 ? origin : ge::FORMAT_ND);
        faker.NodeInputTd(i, ge::DT_FLOAT16, fmt, i == 1 || i == 2 ? ge::FORMAT_FRACTAL_Z : fmt);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMultiConv2d");
    if (impl == nullptr || impl->infer_shape == nullptr || context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto status = impl->infer_shape(context);
    if (status == ge::GRAPH_SUCCESS) { output = *context->GetOutputShape(0); }
    return status;
}
}

TEST(FusedMultiConv2dInferShape, mixed_non_square_kernels_preserve_unpadded_cout)
{
    gert::Shape output;
    ASSERT_EQ(Infer({64, 32, 1, 3}, {2, 64, 3, 1}, ge::FORMAT_NCHW, output), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output.GetDimNum(), 4U);
    EXPECT_EQ(output.GetDim(0), 1);
    EXPECT_EQ(output.GetDim(1), 2); // FRACTAL_Z physical N block is 16; true Cout is 2.
    EXPECT_EQ(output.GetDim(2), 10);
    EXPECT_EQ(output.GetDim(3), 15);
}

TEST(FusedMultiConv2dInferShape, logical_axes_follow_the_origin_format)
{
    for (ge::Format fmt : {ge::FORMAT_NHWC, ge::FORMAT_HWCN}) {
        const auto f1 = fmt == ge::FORMAT_NHWC ? std::vector<int64_t>{64, 1, 3, 32}
                                              : std::vector<int64_t>{1, 3, 32, 64};
        const auto f2 = fmt == ge::FORMAT_NHWC ? std::vector<int64_t>{2, 3, 1, 64}
                                              : std::vector<int64_t>{3, 1, 64, 2};
        gert::Shape output;
        ASSERT_EQ(Infer(f1, f2, fmt, output), ge::GRAPH_SUCCESS);
        EXPECT_EQ(output.GetDim(1), 2);
        EXPECT_EQ(output.GetDim(2), 10);
        EXPECT_EQ(output.GetDim(3), 15);
    }
}

TEST(FusedMultiConv2dInferShape, rejects_missing_or_inconsistent_logical_metadata)
{
    gert::Shape output;
    EXPECT_EQ(Infer({64, 32, 1, 3}, {2, 64, 3, 1}, ge::FORMAT_ND, output), ge::GRAPH_FAILED);
    EXPECT_EQ(Infer({64, 32, 1}, {2, 64, 3, 1}, ge::FORMAT_NCHW, output), ge::GRAPH_FAILED);
    EXPECT_EQ(Infer({64, 32, 0, 3}, {2, 64, 3, 1}, ge::FORMAT_NCHW, output), ge::GRAPH_FAILED);
    EXPECT_EQ(Infer({64, 16, 1, 3}, {2, 64, 3, 1}, ge::FORMAT_NCHW, output), ge::GRAPH_FAILED);
    EXPECT_EQ(Infer({64, 32, 1, 3}, {2, 32, 3, 1}, ge::FORMAT_NCHW, output), ge::GRAPH_FAILED);
}

TEST(FusedMultiConv2dInferShape, omitted_geometry_uses_unit_stride_and_zero_padding)
{
    gert::Shape output;
    ASSERT_EQ(Infer({64, 32, 3, 3}, {96, 64, 3, 3}, ge::FORMAT_NCHW, output, true), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output.GetDim(0), 1);
    EXPECT_EQ(output.GetDim(1), 96);
    EXPECT_EQ(output.GetDim(2), 16);
    EXPECT_EQ(output.GetDim(3), 26);
}

TEST(FusedMultiConv2dInferShape, malformed_geometry_and_unrepresentable_padding_are_rejected)
{
    gert::Shape output;
    for (const auto& strides : std::vector<std::vector<int64_t>>{{}, {1}, {0, 1}, {1, -1}}) {
        EXPECT_EQ(Infer({64, 32, 3, 3}, {96, 64, 3, 3}, ge::FORMAT_NCHW, output, false,
                        strides, {0,0,0,0,0,0,0,0}), ge::GRAPH_FAILED);
    }
    for (const auto& pads : std::vector<std::vector<int64_t>>{{}, {0}, {-1, 0},
             {std::numeric_limits<int>::max(), 0}, {0, std::numeric_limits<int>::max()}}) {
        EXPECT_EQ(Infer({64, 32, 3, 3}, {96, 64, 3, 3}, ge::FORMAT_NCHW, output, false,
                        {1,1,1,1}, pads), ge::GRAPH_FAILED);
    }
}

namespace {
ge::graphStatus InferDtype(ge::DataType input, int64_t attr, bool omitted, ge::DataType& output)
{
    gert::InferDataTypeContextFaker faker;
    faker.SetOpType("FusedMultiConv2d").NodeIoNum(9,1).IrInstanceNum({1,2,2,2,2},{1});
    std::vector<std::pair<std::string,Ops::NN::AnyValue>> attrs={
        {"bias_mask",Ops::NN::AnyValue::CreateFrom<std::vector<bool>>({false,false})}};
    if (!omitted) { attrs.emplace_back("dtype",Ops::NN::AnyValue::CreateFrom<int64_t>(attr)); }
    faker.NodeAttrs(attrs);
    std::vector<ge::DataType> dtypes(9,input); std::vector<void*> ptrs;
    for (auto& dt:dtypes) { ptrs.push_back(&dt); }
    ge::DataType out=ge::DT_UNDEFINED;
    faker.InputDataTypes(ptrs).OutputDataTypes({&out});
    auto holder=faker.Build(); auto* context=holder.GetContext<gert::InferDataTypeContext>();
    auto* impl=gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMultiConv2d");
    if (!context||!impl||!impl->infer_datatype) { return ge::GRAPH_FAILED; }
    const auto status=impl->infer_datatype(context); output=context->GetOutputDataType(0); return status;
}
}
TEST(FusedMultiConv2dInferDataType, DefaultFollowsInputAndExplicitOutputIsHonored)
{
    ge::DataType output;
    for (auto input:{ge::DT_FLOAT16,ge::DT_INT8}) {
        ASSERT_EQ(InferDtype(input,-1,true,output),ge::GRAPH_SUCCESS); EXPECT_EQ(output,input);
        ASSERT_EQ(InferDtype(input,-1,false,output),ge::GRAPH_SUCCESS); EXPECT_EQ(output,input);
        for (auto explicitType:{ge::DT_FLOAT16,ge::DT_INT8}) {
            ASSERT_EQ(InferDtype(input,explicitType,false,output),ge::GRAPH_SUCCESS); EXPECT_EQ(output,explicitType);
        }
    }
    EXPECT_EQ(InferDtype(ge::DT_INT8,0,false,output),ge::GRAPH_FAILED);
    EXPECT_EQ(InferDtype(ge::DT_FLOAT,-1,false,output),ge::GRAPH_FAILED);
}

TEST(FusedMultiConv2dInferShape, RejectsUnequalStridesAndEachAsymmetricPaddingSide)
{
    gert::Shape output;
    EXPECT_EQ(Infer({64,32,3,3},{96,64,3,3},ge::FORMAT_NCHW,output,false,
                    {1,2,1,1},{0,0,0,0,0,0,0,0}),ge::GRAPH_FAILED);
    EXPECT_EQ(Infer({64,32,3,3},{96,64,3,3},ge::FORMAT_NCHW,output,false,
                    {1,1,1,2},{0,0,0,0,0,0,0,0}),ge::GRAPH_FAILED);
    for (size_t i=0;i<8;++i) {
        std::vector<int64_t> pads(8,1); pads[i]=0;
        EXPECT_EQ(Infer({64,32,3,3},{96,64,3,3},ge::FORMAT_NCHW,output,false,
                        {1,1,1,1},pads),ge::GRAPH_FAILED);
    }
}
