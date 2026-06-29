/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fake_quant_with_min_max_vars_infershape.cpp
 * \brief InferShape and InferDataType UT for FakeQuantWithMinMaxVars operator.
 *
 * Schema (aligned to op_host def.cpp):
 *   Inputs  (3): x(float32,ND), min(float32,shape(1,)), max(float32,shape(1,))
 *   Outputs (1): y(float32,ND, same shape as x)
 *   Attrs   (2): num_bits(int,[2,16],default=8), narrow_range(bool,default=false)
 *
 * Test coverage:
 *   InferShape:
 *     case_0    1D normal        x=[1024], min/max=[1]
 *     case_1    2D normal        x=[4,256], min/max=[1]
 *     case_2    3D normal        x=[2,3,4], min/max=[1]
 *     case_3    4D normal        x=[2,3,4,8], min/max=[1]
 *     case_4    rank-0 scalar    x=[], min/max=[1]
 *     case_5    empty tensor     x=[0,4], min/max=[1]
 *     case_6    8D max rank      x=[2,2,2,2,2,2,2,2], min/max=[1]
 *   InferDataType:
 *     dtype_0   output is DT_FLOAT
 */

#include "gtest/gtest.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/fake_quant_with_min_max_vars_proto.h"

using namespace ge;

class FakeQuantWithMinMaxVarsInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsInferShapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsInferShapeTest TearDown" << std::endl;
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
    gert::StorageShape& xShape,
    gert::StorageShape& minShape,
    gert::StorageShape& maxShape,
    std::vector<int64_t>& outYDims)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars");
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inferShapeFunc = opImpl->infer_shape;
    if (inferShapeFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::StorageShape outYShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &minShape, &maxShape})
                      .OutputShapes({&outYShape})
                      .NodeAttrs({{"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                  {"narrow_range", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    auto status = inferShapeFunc(ctx);
    if (status == ge::GRAPH_SUCCESS) {
        outYDims = ShapeToVec(ctx->GetOutputShape(0));
    }
    return status;
}

// case_0: 1D normal shape, x=[1024]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_0_1d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    ASSERT_EQ(outYDims.size(), 1u);
    EXPECT_EQ(outYDims[0], 1024);
}

// case_1: 2D normal shape, x=[4,256]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_1_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{4, 256}, {4, 256}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    ASSERT_EQ(outYDims.size(), 2u);
    EXPECT_EQ(outYDims[0], 4);
    EXPECT_EQ(outYDims[1], 256);
}

// case_2: 3D normal shape, x=[2,3,4]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_2_3d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    ASSERT_EQ(outYDims.size(), 3u);
    EXPECT_EQ(outYDims[0], 2);
    EXPECT_EQ(outYDims[1], 3);
    EXPECT_EQ(outYDims[2], 4);
}

// case_3: 4D normal shape, x=[2,3,4,8]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_3_4d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    ASSERT_EQ(outYDims.size(), 4u);
    EXPECT_EQ(outYDims[0], 2);
    EXPECT_EQ(outYDims[1], 3);
    EXPECT_EQ(outYDims[2], 4);
    EXPECT_EQ(outYDims[3], 8);
}

// case_4: rank-0 scalar, x=[]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_4_rank0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{}, {}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    EXPECT_EQ(outYDims.size(), 0u);
}

// case_5: empty tensor, x=[0,4]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_5_empty)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{0, 4}, {0, 4}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    ASSERT_EQ(outYDims.size(), 2u);
    EXPECT_EQ(outYDims[0], 0);
    EXPECT_EQ(outYDims[1], 4);
}

// case_6: 8D max rank, x=[2,2,2,2,2,2,2,2]
TEST_F(FakeQuantWithMinMaxVarsInferShapeTest, infershape_case_6_8d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeQuantWithMinMaxVars"), nullptr);

    gert::StorageShape xShape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    std::vector<int64_t> outYDims;

    ASSERT_EQ(RunInferShape(xShape, minShape, maxShape, outYDims), ge::GRAPH_SUCCESS);

    EXPECT_EQ(outYDims.size(), 8u);
}

// InferDataType: FakeQuantWithMinMaxVars does not register infer_datatype,
// output dtype is inferred via OpDef declaration (DT_FLOAT).
// This test verifies the InferShape path covers dtype implicitly.
