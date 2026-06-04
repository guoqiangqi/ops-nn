/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "ut_op_util.h"
#include "../../../op_graph/rms_norm_dynamic_quant_proto.h"

using namespace std;
using namespace ge;

class RmsNormDynamicQuantInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RmsNormDynamicQuantInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "RmsNormDynamicQuantInfershapeTest TearDown" << std::endl;
    }
};

// ============================================================================
// InferShape — smooth_scale2 exists → y2 = x shape
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, smooth2_exist_y2_equals_x)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gammaShape = {{16}, {16}};
    gert::StorageShape smoothShape = {{16}, {16}};

    // 4 inputs: x, gamma, smooth_scale1, smooth_scale2
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 4)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &smoothShape, &smoothShape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .Build();

    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(ctx), ge::GRAPH_SUCCESS);

    vector<int64_t> expectedY2Shape = {1, 1, 16};
    vector<int64_t> outputY2Shape;
    auto* y2 = ctx->GetOutputShape(1);
    for (size_t i = 0; i < y2->GetDimNum(); ++i) {
        outputY2Shape.push_back(y2->GetDim(i));
    }
    EXPECT_EQ(outputY2Shape, expectedY2Shape);
}

// ============================================================================
// InferShape — smooth_scale2 absent → y2 = {1}
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, smooth2_absent_y2_ones)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gammaShape = {{16}, {16}};
    gert::StorageShape smoothShape = {{16}, {16}};


    // 3 inputs: x, gamma, smooth_scale1. smooth_scale2 absent.
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &smoothShape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .Build();

    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(ctx), ge::GRAPH_SUCCESS);

    vector<int64_t> expectedY2Shape = {1};
    vector<int64_t> outputY2Shape;
    auto* y2 = ctx->GetOutputShape(1);
    for (size_t i = 0; i < y2->GetDimNum(); ++i) {
        outputY2Shape.push_back(y2->GetDim(i));
    }
    EXPECT_EQ(outputY2Shape, expectedY2Shape);
}

// ============================================================================
// InferDtype — fp16 input, dst_type = INT8
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, dtype_fp16_int8)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant"), nullptr);
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant")->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    ge::DataType inRef = DT_FLOAT16;
    ge::DataType outRef = DT_INT8;
    ge::DataType scaleRef = DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(5)
                      .NodeIoNum(5, 4)
                      .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(4, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"output_mask", Ops::NN::AnyValue::CreateFrom<vector<bool>>({})},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_INT8)}})
                      .InputDataTypes({&inRef, &inRef, &inRef, &inRef, &inRef})
                      .Build();

    auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDtypeFunc(ctx), ge::GRAPH_SUCCESS);

    EXPECT_EQ(ctx->GetOutputDataType(0), DT_INT8);
    EXPECT_EQ(ctx->GetOutputDataType(1), DT_INT8);
    EXPECT_EQ(ctx->GetOutputDataType(2), DT_FLOAT);
    EXPECT_EQ(ctx->GetOutputDataType(3), DT_FLOAT);
}

// ============================================================================
// InferDtype — bf16 input, dst_type = INT4
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, dtype_bf16_int4)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant"), nullptr);
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicQuant")->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    ge::DataType inRef = DT_BF16;
    ge::DataType outRef = DT_INT4;
    ge::DataType scaleRef = DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(5)
                      .NodeIoNum(5, 4)
                      .NodeInputTd(0, DT_BF16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, DT_BF16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, DT_BF16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, DT_BF16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(4, DT_BF16, FORMAT_ND, FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"output_mask", Ops::NN::AnyValue::CreateFrom<vector<bool>>({})},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(DT_INT4)}})
                      .InputDataTypes({&inRef, &inRef, &inRef, &inRef, &inRef})
                      .Build();

    auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDtypeFunc(ctx), ge::GRAPH_SUCCESS);

    EXPECT_EQ(ctx->GetOutputDataType(0), DT_INT4);
    EXPECT_EQ(ctx->GetOutputDataType(1), DT_INT4);
    EXPECT_EQ(ctx->GetOutputDataType(2), DT_FLOAT);
    EXPECT_EQ(ctx->GetOutputDataType(3), DT_FLOAT);
}
