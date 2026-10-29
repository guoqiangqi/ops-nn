/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_quant_max_v2_infershape.cpp
 * @brief Unit test for QuantMaxV2 infer shape and datatype
 */

#include <gtest/gtest.h>
#include <vector>
#include <string>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "infer_shape_context_faker.h"
#include "infer_datatype_context_faker.h"
#include "ut_op_util.h"
#include "ut_op_common.h"

using namespace std;
using namespace ge;

namespace {

// The op declares 3 inputs and 3 outputs: y, amax (mandatory) and y_scale (dynamic only).
constexpr size_t NODE_IO_NUM_INPUT = 3;
constexpr size_t NODE_IO_NUM_OUTPUT = 3;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_AMAX_INDEX = 1;
constexpr size_t OUTPUT_Y_SCALE_INDEX = 2;

class QuantMaxV2InferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "QuantMaxV2InferShapeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "QuantMaxV2InferShapeTest TearDown" << std::endl; }
};

} // namespace

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_infershape_basic)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .IrInstanceNum({1, 1, 1}, {1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &group_list_shape})
                      .OutputShapes({&y_shape, &amax_shape, &yscale_shape})
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);

    const gert::Shape* output_y_shape = ctx->GetOutputShape(OUTPUT_Y_INDEX);
    ASSERT_NE(output_y_shape, nullptr);
    EXPECT_EQ(output_y_shape->GetDimNum(), 2);
    EXPECT_EQ(output_y_shape->GetDim(0), 6);
    EXPECT_EQ(output_y_shape->GetDim(1), 128);

    // amax is mandatory and always carries [numGroups].
    const gert::Shape* output_amax_shape = ctx->GetOutputShape(OUTPUT_AMAX_INDEX);
    ASSERT_NE(output_amax_shape, nullptr);
    EXPECT_EQ(output_amax_shape->GetDimNum(), 1);
    EXPECT_EQ(output_amax_shape->GetDim(0), 3);

    // Static quantization (scale present) leaves y_scale empty.
    const gert::Shape* output_yscale_shape = ctx->GetOutputShape(OUTPUT_Y_SCALE_INDEX);
    ASSERT_NE(output_yscale_shape, nullptr);
    EXPECT_EQ(output_yscale_shape->GetDimNum(), 1);
    EXPECT_EQ(output_yscale_shape->GetDim(0), 0);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_infershape_single_group)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape({1024, 512}, {1024, 512});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape group_list_shape({1}, {1});
    gert::StorageShape y_shape({1024, 512}, {1024, 512});
    gert::StorageShape amax_shape({1}, {1});
    gert::StorageShape yscale_shape({0}, {0});

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .IrInstanceNum({1, 1, 1}, {1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &group_list_shape})
                      .OutputShapes({&y_shape, &amax_shape, &yscale_shape})
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);

    const gert::Shape* output_amax_shape = ctx->GetOutputShape(OUTPUT_AMAX_INDEX);
    ASSERT_NE(output_amax_shape, nullptr);
    EXPECT_EQ(output_amax_shape->GetDimNum(), 1);
    EXPECT_EQ(output_amax_shape->GetDim(0), 1);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_infershape_multi_dim)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape({2, 4, 8, 16}, {2, 4, 8, 16});
    gert::StorageShape scale_shape({4}, {4});
    gert::StorageShape group_list_shape({4}, {4});
    gert::StorageShape y_shape({2, 4, 8, 16}, {2, 4, 8, 16});
    gert::StorageShape amax_shape({4}, {4});
    gert::StorageShape yscale_shape({0}, {0});

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .IrInstanceNum({1, 1, 1}, {1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &group_list_shape})
                      .OutputShapes({&y_shape, &amax_shape, &yscale_shape})
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);

    const gert::Shape* output_y_shape = ctx->GetOutputShape(OUTPUT_Y_INDEX);
    ASSERT_NE(output_y_shape, nullptr);
    EXPECT_EQ(output_y_shape->GetDimNum(), 4);

    const gert::Shape* output_amax_shape = ctx->GetOutputShape(OUTPUT_AMAX_INDEX);
    ASSERT_NE(output_amax_shape, nullptr);
    EXPECT_EQ(output_amax_shape->GetDim(0), 4);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_infershape_8dim)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape({1, 2, 2, 2, 2, 2, 2, 2}, {1, 2, 2, 2, 2, 2, 2, 2});
    gert::StorageShape scale_shape({2}, {2});
    gert::StorageShape group_list_shape({2}, {2});
    gert::StorageShape y_shape({1, 2, 2, 2, 2, 2, 2, 2}, {1, 2, 2, 2, 2, 2, 2, 2});
    gert::StorageShape amax_shape({2}, {2});
    gert::StorageShape yscale_shape({0}, {0});

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .IrInstanceNum({1, 1, 1}, {1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &group_list_shape})
                      .OutputShapes({&y_shape, &amax_shape, &yscale_shape})
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);

    const gert::Shape* output_y_shape = ctx->GetOutputShape(OUTPUT_Y_INDEX);
    ASSERT_NE(output_y_shape, nullptr);
    EXPECT_EQ(output_y_shape->GetDimNum(), 8);
}

// Dynamic mode: amax and y_scale both carry [numGroups].
TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_infershape_dynamic_yscale)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape({8, 64}, {8, 64});
    gert::StorageShape scale_shape({2}, {2});
    gert::StorageShape group_list_shape({2}, {2});
    gert::StorageShape y_shape({8, 64}, {8, 64});
    gert::StorageShape amax_shape({2}, {2});
    gert::StorageShape yscale_shape({2}, {2});

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .IrInstanceNum({1, 1, 1}, {1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &group_list_shape})
                      .OutputShapes({&y_shape, &amax_shape, &yscale_shape})
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);

    const gert::Shape* output_amax_shape = ctx->GetOutputShape(OUTPUT_AMAX_INDEX);
    ASSERT_NE(output_amax_shape, nullptr);
    EXPECT_EQ(output_amax_shape->GetDim(0), 2);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_fp32_fp8_e5m2)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_FLOAT;
    ge::DataType scale_dtype = ge::DT_FLOAT;
    ge::DataType group_list_dtype = ge::DT_INT64;
    ge::DataType y_dtype = ge::DT_FLOAT8_E5M2;
    ge::DataType amax_dtype = ge::DT_FLOAT;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(448.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_Y_INDEX), ge::DT_FLOAT8_E5M2);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_AMAX_INDEX), ge::DT_FLOAT);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_Y_SCALE_INDEX), ge::DT_FLOAT);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_fp16_hifloat8)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_FLOAT16;
    ge::DataType scale_dtype = ge::DT_FLOAT;
    ge::DataType group_list_dtype = ge::DT_INT64;
    ge::DataType y_dtype = ge::DT_HIFLOAT8;
    ge::DataType amax_dtype = ge::DT_FLOAT16;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("round")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(32768.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_Y_INDEX), ge::DT_HIFLOAT8);
    // amax mirrors x dtype, not y dtype.
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_AMAX_INDEX), ge::DT_FLOAT16);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_bf16_fp8_e4m3fn)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_BF16;
    ge::DataType scale_dtype = ge::DT_FLOAT;
    ge::DataType group_list_dtype = ge::DT_INT64;
    ge::DataType y_dtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType amax_dtype = ge::DT_BF16;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(448.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_Y_INDEX), ge::DT_FLOAT8_E4M3FN);
    EXPECT_EQ(ctx->GetOutputDataType(OUTPUT_AMAX_INDEX), ge::DT_BF16);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_invalid_x_dtype)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_INT32;
    ge::DataType scale_dtype = ge::DT_FLOAT;
    ge::DataType group_list_dtype = ge::DT_INT64;
    ge::DataType y_dtype = ge::DT_FLOAT8_E5M2;
    ge::DataType amax_dtype = ge::DT_INT32;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(448.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_FAILED);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_invalid_scale_dtype)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_FLOAT;
    ge::DataType scale_dtype = ge::DT_FLOAT16;
    ge::DataType group_list_dtype = ge::DT_INT64;
    ge::DataType y_dtype = ge::DT_FLOAT8_E5M2;
    ge::DataType amax_dtype = ge::DT_FLOAT;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(448.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_FAILED);
}

TEST_F(QuantMaxV2InferShapeTest, quant_max_v2_inferdatatype_invalid_grouplist_dtype)
{
    std::string op_type("QuantMaxV2");

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);

    ge::DataType x_dtype = ge::DT_FLOAT;
    ge::DataType scale_dtype = ge::DT_FLOAT;
    ge::DataType group_list_dtype = ge::DT_INT32;
    ge::DataType y_dtype = ge::DT_FLOAT8_E5M2;
    ge::DataType amax_dtype = ge::DT_FLOAT;
    ge::DataType yscale_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&x_dtype, &scale_dtype, &group_list_dtype})
                      .OutputDataTypes({&y_dtype, &amax_dtype, &yscale_dtype})
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(448.0f)}})
                      .Build();

    auto ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(ctx), ge::GRAPH_FAILED);
}
