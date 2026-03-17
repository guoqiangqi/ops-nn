/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * @file test_rms_norm_dynamic_mx_quant_infershape.cpp
 * @brief InferShape UT for RmsNormDynamicMxQuant
 * @version 1.0
 */

#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "error_util.h"

// dst_type enum values
static constexpr int64_t DT_FP4_E2M1 = 40;
static constexpr int64_t DT_FP4_E1M2 = 41;
static constexpr int64_t DT_FP8_E4M3FN = 36;
static constexpr int64_t DT_FP8_E5M2 = 35;

class RmsNormDynamicMxQuantInferShape : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "RmsNormDynamicMxQuant InferShape Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "RmsNormDynamicMxQuant InferShape Test TearDown" << std::endl;
    }
};

/**
 * @brief Test case 1: FP8_E5M2 output with basic 2D shape [batch, hidden]
 * Input: x1=[4, 128], gamma=[128]
 * Output: y=[4, 128], mxscale=[4, 4], rstd=[4]
 * Calculation: hidden_size=128, scaleNum=ceil(128/32)=4, scaleDim=ceil_align(4,2)=4
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_fp8_e5m2_basic_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{4, 128}, {4, 128}};
    gert::StorageShape gammaShape = {{128}, {128}};
    gert::StorageShape yShape = {{4, 128}, {4, 128}};
    gert::StorageShape mxscaleShape = {{4, 4}, {4, 4}};
    gert::StorageShape rstdShape = {{4}, {4}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP8_E5M2), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP8_E5M2)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // Verify y shape = x1 shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[4, 128]");
    
    // Verify mxscale shape for FP8: [batch, ceil_align(scaleNum, 2)]
    // scaleNum = ceil(128/32) = 4, scaleDim = ceil_align(4, 2) = 4
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[4, 4]");
    
    // Verify rstd shape: [batch]
    auto rstd_output = context->GetOutputShape(2);
    ASSERT_EQ(Shape2String(*rstd_output), "[4]");
}

/**
 * @brief Test case 2: FP4_E2M1 output with basic 2D shape
 * Input: x1=[2, 64], gamma=[64]
 * Output: y=[2, 64], mxscale=[2, 1, 2], rstd=[2]
 * Calculation: hidden_size=64, scaleNum=ceil(64/32)=2, scaleGroupDim=ceil(2/2)=1
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_fp4_e2m1_basic_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{2, 64}, {2, 64}};
    gert::StorageShape gammaShape = {{64}, {64}};
    gert::StorageShape yShape = {{2, 64}, {2, 64}};
    gert::StorageShape mxscaleShape = {{2, 1, 2}, {2, 1, 2}};
    gert::StorageShape rstdShape = {{2}, {2}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP4_E2M1), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP4_E2M1)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();

    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

    // Verify y shape = x1 shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[2, 64]");
    
    // Verify mxscale shape for FP4: [batch, ceil(scaleNum/2), 2]
    // scaleNum = ceil(64/32) = 2, scaleGroupDim = ceil(2/2) = 1
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[2, 1, 2]");
    
    // Verify rstd shape: [batch]
    auto rstd_output = context->GetOutputShape(2);
    ASSERT_EQ(Shape2String(*rstd_output), "[2]");
}

/**
 * @brief Test case 3: FP8_E4M3FN output with 3D shape [batch, seq, hidden]
 * Input: x1=[2, 8, 256], gamma=[256]
 * Output: y=[2, 8, 256], mxscale=[2, 8, 8], rstd=[2, 8]
 * Calculation: hidden_size=256, scaleNum=ceil(256/32)=8, scaleDim=ceil_align(8,2)=8
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_fp8_e4m3_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{2, 8, 256}, {2, 8, 256}};
    gert::StorageShape gammaShape = {{256}, {256}};
    gert::StorageShape yShape = {{2, 8, 256}, {2, 8, 256}};
    gert::StorageShape mxscaleShape = {{2, 8, 8}, {2, 8, 8}};
    gert::StorageShape rstdShape = {{2, 8}, {2, 8}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP8_E4M3FN), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP8_E4M3FN)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // Verify y shape = x1 shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[2, 8, 256]");
    
    // Verify mxscale shape for FP8
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[2, 8, 8]");
    
    // Verify rstd shape: [batch, seq]
    auto rstd_output = context->GetOutputShape(2);
    ASSERT_EQ(Shape2String(*rstd_output), "[2, 8]");
}

/**
 * @brief Test case 4: FP4_E1M2 output with large hidden size
 * Input: x1=[1, 512], gamma=[512]
 * Output: y=[1, 512], mxscale=[1, 8, 2], rstd=[1]
 * Calculation: hidden_size=512, scaleNum=ceil(512/32)=16, scaleGroupDim=ceil(16/2)=8
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_fp4_e1m2_large_hidden)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{1, 512}, {1, 512}};
    gert::StorageShape gammaShape = {{512}, {512}};
    gert::StorageShape yShape = {{1, 512}, {1, 512}};
    gert::StorageShape mxscaleShape = {{1, 8, 2}, {1, 8, 2}};
    gert::StorageShape rstdShape = {{1}, {1}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP4_E1M2), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP4_E1M2)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // Verify y shape = x1 shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[1, 512]");
    
    // Verify mxscale shape for FP4
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[1, 8, 2]");
    
    // Verify rstd shape: [batch]
    auto rstd_output = context->GetOutputShape(2);
    ASSERT_EQ(Shape2String(*rstd_output), "[1]");
}

/**
 * @brief Test case 5: Test without rstd output (only 2 outputs)
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_without_rstd)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{4, 128}, {4, 128}};
    gert::StorageShape gammaShape = {{128}, {128}};
    gert::StorageShape yShape = {{4, 128}, {4, 128}};
    gert::StorageShape mxscaleShape = {{4, 4}, {4, 4}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP8_E5M2), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP8_E5M2)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // Verify y shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[4, 128]");
    
    // Verify mxscale shape
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[4, 4]");
}

/**
 * @brief Test case 6: Test with default dst_type (should be FP4_E2M1)
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_default_dst_type)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{2, 64}, {2, 64}};
    gert::StorageShape gammaShape = {{64}, {64}};
    gert::StorageShape yShape = {{2, 64}, {2, 64}};
    gert::StorageShape mxscaleShape = {{2, 1, 2}, {2, 1, 2}};
    gert::StorageShape rstdShape = {{2}, {2}};
    
    // Don't set dst_type attribute - should use default
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP4_E2M1), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // With default dst_type (FP4), mxscale should have 3 dims
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[2, 1, 2]");
}

/**
 * @brief Test case 7: Verify operator is registered and functions exist
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_op_registered)
{
    std::string op_type("RmsNormDynamicMxQuant");
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    
    ASSERT_NE(op_impl, nullptr);
    EXPECT_NE(op_impl->infer_shape, nullptr);
    EXPECT_NE(op_impl->infer_datatype, nullptr);
    EXPECT_NE(op_impl->tiling, nullptr);
}

/**
 * @brief Test case 8: InferDataType test for FP8_E5M2
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_datatype_fp8_e5m2)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    
    ge::DataType input_x_ref = ge::DT_FLOAT16;
    ge::DataType input_gamma_ref = ge::DT_FLOAT16;
    ge::DataType output_y_ref = static_cast<ge::DataType>(DT_FP8_E5M2);
    ge::DataType output_mxscale_ref = ge::DT_FLOAT8_E8M0;
    ge::DataType output_rstd_ref = ge::DT_FLOAT;
    
    auto context_holder = gert::InferDataTypeContextFaker()
        .IrInputNum(1)
        .NodeIoNum(2, 3)
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP8_E5M2), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputDataTypes({&input_x_ref, &input_gamma_ref})
        .OutputDataTypes({&output_y_ref, &output_mxscale_ref, &output_rstd_ref})
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP8_E5M2)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);
    
    EXPECT_EQ(context->GetOutputDataType(0), static_cast<ge::DataType>(DT_FP8_E5M2));
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT8_E8M0);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
}

/**
 * @brief Test case 9: InferDataType test for FP4_E2M1
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_datatype_fp4_e2m1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    
    ge::DataType input_x_ref = ge::DT_BF16;
    ge::DataType input_gamma_ref = ge::DT_BF16;
    ge::DataType output_y_ref = static_cast<ge::DataType>(DT_FP4_E2M1);
    ge::DataType output_mxscale_ref = ge::DT_FLOAT8_E8M0;
    ge::DataType output_rstd_ref = ge::DT_FLOAT;
    
    auto context_holder = gert::InferDataTypeContextFaker()
        .IrInputNum(1)
        .NodeIoNum(2, 3)
        .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP4_E2M1), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputDataTypes({&input_x_ref, &input_gamma_ref})
        .OutputDataTypes({&output_y_ref, &output_mxscale_ref, &output_rstd_ref})
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP4_E2M1)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);
    
    EXPECT_EQ(context->GetOutputDataType(0), static_cast<ge::DataType>(DT_FP4_E2M1));
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT8_E8M0);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
}

/**
 * @brief Test case 10: Test with multi-dimensional gamma (gamma has same trailing dims as x1)
 */
TEST_F(RmsNormDynamicMxQuantInferShape, infershape_multidim_gamma)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x1Shape = {{2, 4, 8, 128}, {2, 4, 8, 128}};  // 4D input
    gert::StorageShape gammaShape = {{8, 128}, {8, 128}};             // 2D gamma (last 2 dims of x1)
    gert::StorageShape yShape = {{2, 4, 8, 128}, {2, 4, 8, 128}};
    // gamma total size = 8*128 = 1024, scaleNum = ceil(1024/32) = 32, scaleDim = ceil_align(32,2) = 32
    gert::StorageShape mxscaleShape = {{2, 4, 8, 32}, {2, 4, 8, 32}};
    gert::StorageShape rstdShape = {{2, 4}, {2, 4}};
    
    auto context_holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 3)
        .IrInstanceNum({1, 1})
        .InputShapes({&x1Shape, &gammaShape})
        .OutputShapes({&yShape, &mxscaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, static_cast<ge::DataType>(DT_FP8_E5M2), ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_FP8_E5M2)},
                    {"quant_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")}})
        .Build();
    
    auto context = context_holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    
    // Verify y shape = x1 shape
    auto y_output = context->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*y_output), "[2, 4, 8, 128]");
    
    // Verify mxscale shape
    // gamma total size = 8*128 = 1024, scaleNum = ceil(1024/32) = 32, scaleDim = ceil_align(32,2) = 32
    auto mxscale_output = context->GetOutputShape(1);
    ASSERT_EQ(Shape2String(*mxscale_output), "[2, 4, 8, 32]");
    
    // Verify rstd shape: [batch_dims] = [2, 4]
    auto rstd_output = context->GetOutputShape(2);
    ASSERT_EQ(Shape2String(*rstd_output), "[2, 4]");
}
