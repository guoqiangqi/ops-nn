/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

using ge::FORMAT_NCHW;
using ge::FORMAT_ND;

struct AdaptiveMaxPool2dProtoTestParam {
    string caseName;

    std::initializer_list<int64_t> xOriShape;
    std::initializer_list<int64_t> yOriShape;

    ge::Format xOriFormat;
    ge::Format yOriFormat;

    std::vector<int64_t> outputSize;
    int64_t indicesDtype;
    bool result;
};

class AdaptiveMaxPool2dRuntimeProtoTest : public testing::TestWithParam<AdaptiveMaxPool2dProtoTestParam> {};

TEST_P(AdaptiveMaxPool2dRuntimeProtoTest, general_cases)
{
    AdaptiveMaxPool2dProtoTestParam param = GetParam();
    std::cout << "run case " << param.caseName << std::endl;
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_shape;

    gert::StorageShape xShape = {param.xOriShape, {}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape indicesShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, param.xOriFormat, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, param.yOriFormat, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_INT32, param.yOriFormat, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs(
                          {{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.outputSize)},
                           {"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(param.indicesDtype)}})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &indicesShape})
                      .Build();

    if (param.result) {
        ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
        gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        gert::Shape* indices = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
        ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(gert::Shape(param.yOriShape)));
        ASSERT_EQ(Ops::Base::ToString(*indices), Ops::Base::ToString(gert::Shape(param.yOriShape)));
    } else {
        ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}

static AdaptiveMaxPool2dProtoTestParam general_cases_params[] = {
    {"AdaptiveMaxPool2dInfershapeSize2",
     {2, 3, 14, 14},
     {2, 3, 7, 5},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {7, 5},
     3,
     true},
    {"AdaptiveMaxPool2dInfershapeSize1",
     {2, 3, 14, 14},
     {2, 3, 7, 7},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {7},
     3,
     true},
    {"AdaptiveMaxPool2dInfershapeSize0",
     {2, 3, 14, 14},
     {2, 3, 14, 14},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {},
     3,
     true},
    {"AdaptiveMaxPool2dInfershape3DInput",
     {3, 14, 14},
     {3, 7, 5},
     FORMAT_ND,
     FORMAT_ND,
     {7, 5},
     3,
     true},
    {"AdaptiveMaxPool2dInfershapeUnRank", {-2}, {-2}, FORMAT_NCHW, FORMAT_NCHW, {}, 3, true},
    {"AdaptiveMaxPool2dInfershapeUnShape", {-1}, {-1}, FORMAT_NCHW, FORMAT_NCHW, {}, 3, true},
    {"AdaptiveMaxPool2dInfershapeInvalidDim5",
     {1, 2, 3, 4, 5},
     {1, 2, 3, 4, 5},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {1, 1},
     3,
     false},
    {"AdaptiveMaxPool2dInfershapeInvalidDim2",
     {1, 2},
     {1, 2},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {1, 1},
     3,
     false},
    {"AdaptiveMaxPool2dInfershapeInvalidSize3",
     {2, 3, 14, 14},
     {2, 3, 14, 14},
     FORMAT_NCHW,
     FORMAT_NCHW,
     {7, 5, 3},
     3,
     false},
};

INSTANTIATE_TEST_CASE_P(AdaptiveMaxPool2d, AdaptiveMaxPool2dRuntimeProtoTest,
                        testing::ValuesIn(general_cases_params));

// ======================== Failure: Missing Attrs ========================

TEST(AdaptiveMaxPool2dInfer, fail_missing_all_attrs)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_shape;

    gert::StorageShape xShape = {{1, 2, 3, 4}, {}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape indicesShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_INT32, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &indicesShape})
                      .Build();

    ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool2dInfer, fail_missing_output_size)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_shape;

    gert::StorageShape xShape = {{1, 2, 3, 4}, {}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape indicesShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_INT32, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs({{"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &indicesShape})
                      .Build();

    ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool2dInfer, fail_missing_indices_dtype)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_shape;

    gert::StorageShape xShape = {{1, 2, 3, 4}, {}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape indicesShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_INT32, FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs(
                          {{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})}})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &indicesShape})
                      .Build();

    ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ======================== InferDataType ========================

TEST(AdaptiveMaxPool2dInfer, infer_dtype_null_context)
{
    auto infer_dtype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_datatype;
    ASSERT_EQ(infer_dtype_func(nullptr), ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool2dInfer, infer_dtype_int32)
{
    auto infer_dtype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_datatype;
    ASSERT_NE(infer_dtype_func, nullptr);

    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType outputDtype = ge::DT_FLOAT16;
    ge::DataType indicesDtype = ge::DT_INT32;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_INT32, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeAttrs(
                          {{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
                           {"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .InputDataTypes({&inputDtype})
                      .OutputDataTypes({&outputDtype, &indicesDtype})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(infer_dtype_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
}

TEST(AdaptiveMaxPool2dInfer, infer_dtype_int64)
{
    auto infer_dtype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool2d")->infer_datatype;
    ASSERT_NE(infer_dtype_func, nullptr);

    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    ge::DataType indicesDtype = ge::DT_INT32;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_INT64, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeAttrs(
                          {{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
                           {"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(9)}})
                      .InputDataTypes({&inputDtype})
                      .OutputDataTypes({&outputDtype, &indicesDtype})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(infer_dtype_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT64);
}
