/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fake_quant_with_min_max_vars_per_channel_gradient_infershape.cpp
 * \brief InferShape and InferDataType UT for FakeQuantWithMinMaxVarsPerChannelGradient.
 *
 * Schema (aligned to op_host def.cpp):
 *   Inputs  (4): gradients(float32,ND), x(float32,ND), min(float32,shape(C,)), max(float32,shape(C,))
 *   Outputs (3): backprops_wrt_x(float32,ND), backprop_wrt_min(float32,shape(C,)), backprop_wrt_max(float32,shape(C,))
 *   Attrs   (2): num_bits(int,[2,16],default=8), narrow_range(bool,default=false)
 *
 * Test coverage:
 *   InferShape:
 *     case_0    2D normal        gradients/x=[4,16], min/max=[16]
 *     case_1    1D normal        gradients/x=[8], min/max=[1]
 *     case_2    3D normal        gradients/x=[2,3,4], min/max=[4]
 *     case_3    4D normal        gradients/x=[2,3,4,8], min/max=[8]
 *     case_4    large channel    gradients/x=[8,1024], min/max=[1024]
 *     case_5    single row       gradients/x=[1,16], min/max=[16]
 *   InferDataType:
 *     dtype_0   all outputs are DT_FLOAT
 */

#include "gtest/gtest.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/fake_quant_with_min_max_vars_per_channel_gradient_proto.h"

using namespace ge;

class FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest TearDown" << std::endl;
    }
};

static std::vector<int64_t> ShapeToVec(const gert::Shape* s)
{
    std::vector<int64_t> v;
    if (s == nullptr) return v;
    for (size_t i = 0; i < s->GetDimNum(); ++i) {
        v.push_back(s->GetDim(i));
    }
    return v;
}

static ge::graphStatus RunInferShape(
    gert::StorageShape& gradShape,
    gert::StorageShape& xShape,
    gert::StorageShape& minShape,
    gert::StorageShape& maxShape,
    std::vector<int64_t>& outBpxDims,
    std::vector<int64_t>& outBpMinDims,
    std::vector<int64_t>& outBpMaxDims)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient");
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inferShapeFunc = opImpl->infer_shape;
    if (inferShapeFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::StorageShape outBpxShape = {{}, {}};
    gert::StorageShape outBpMinShape = {{}, {}};
    gert::StorageShape outBpMaxShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&gradShape, &xShape, &minShape, &maxShape})
                      .OutputShapes({&outBpxShape, &outBpMinShape, &outBpMaxShape})
                      .NodeAttrs({{"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                  {"narrow_range", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    auto status = inferShapeFunc(ctx);
    if (status == ge::GRAPH_SUCCESS) {
        outBpxDims = ShapeToVec(ctx->GetOutputShape(0));
        outBpMinDims = ShapeToVec(ctx->GetOutputShape(1));
        outBpMaxDims = ShapeToVec(ctx->GetOutputShape(2));
    }
    return status;
}

// case_0: 2D normal, gradients/x=[4,16], min/max=[16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_0_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 2u);
    EXPECT_EQ(outBpxDims[0], 4);
    EXPECT_EQ(outBpxDims[1], 16);
    ASSERT_EQ(outBpMinDims.size(), 1u);
    EXPECT_EQ(outBpMinDims[0], 16);
    ASSERT_EQ(outBpMaxDims.size(), 1u);
    EXPECT_EQ(outBpMaxDims[0], 16);
}

// case_1: 1D normal, gradients/x=[8], min/max=[1]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_1_1d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{8}, {8}};
    gert::StorageShape xShape = {{8}, {8}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 1u);
    EXPECT_EQ(outBpxDims[0], 8);
    ASSERT_EQ(outBpMinDims.size(), 1u);
    EXPECT_EQ(outBpMinDims[0], 1);
    ASSERT_EQ(outBpMaxDims.size(), 1u);
    EXPECT_EQ(outBpMaxDims[0], 1);
}

// case_2: 3D normal, gradients/x=[2,3,4], min/max=[4]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_2_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape minShape = {{4}, {4}};
    gert::StorageShape maxShape = {{4}, {4}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 3u);
    EXPECT_EQ(outBpxDims[0], 2);
    EXPECT_EQ(outBpxDims[1], 3);
    EXPECT_EQ(outBpxDims[2], 4);
    ASSERT_EQ(outBpMinDims.size(), 1u);
    EXPECT_EQ(outBpMinDims[0], 4);
}

// case_3: 4D normal, gradients/x=[2,3,4,8], min/max=[8]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_3_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape minShape = {{8}, {8}};
    gert::StorageShape maxShape = {{8}, {8}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 4u);
    EXPECT_EQ(outBpxDims[3], 8);
    ASSERT_EQ(outBpMinDims.size(), 1u);
    EXPECT_EQ(outBpMinDims[0], 8);
}

// case_4: large channel, gradients/x=[8,1024], min/max=[1024]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_4_large_channel)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{8, 1024}, {8, 1024}};
    gert::StorageShape xShape = {{8, 1024}, {8, 1024}};
    gert::StorageShape minShape = {{1024}, {1024}};
    gert::StorageShape maxShape = {{1024}, {1024}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 2u);
    EXPECT_EQ(outBpxDims[0], 8);
    EXPECT_EQ(outBpxDims[1], 1024);
    ASSERT_EQ(outBpMinDims.size(), 1u);
    EXPECT_EQ(outBpMinDims[0], 1024);
}

// case_5: single row, gradients/x=[1,16], min/max=[16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, infershape_case_5_single_row)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient"), nullptr);

    gert::StorageShape gradShape = {{1, 16}, {1, 16}};
    gert::StorageShape xShape = {{1, 16}, {1, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    std::vector<int64_t> outBpxDims, outBpMinDims, outBpMaxDims;

    ASSERT_EQ(RunInferShape(gradShape, xShape, minShape, maxShape, outBpxDims, outBpMinDims, outBpMaxDims),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(outBpxDims.size(), 2u);
    EXPECT_EQ(outBpxDims[0], 1);
    EXPECT_EQ(outBpxDims[1], 16);
}

// InferDataType test
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInferShapeTest, inferdatatype_case_0)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVarsPerChannelGradient");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType gradDtype = ge::DT_FLOAT;
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType minDtype = ge::DT_FLOAT;
    ge::DataType maxDtype = ge::DT_FLOAT;
    ge::DataType outBpxDtype = ge::DT_UNDEFINED;
    ge::DataType outBpMinDtype = ge::DT_UNDEFINED;
    ge::DataType outBpMaxDtype = ge::DT_UNDEFINED;

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputDataTypes({&gradDtype, &xDtype, &minDtype, &maxDtype})
                      .OutputDataTypes({&outBpxDtype, &outBpMinDtype, &outBpMaxDtype})
                      .Build();

    ASSERT_EQ(inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);

    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(1), ge::DT_FLOAT);
    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(2), ge::DT_FLOAT);
}
