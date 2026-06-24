/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <gtest/gtest.h>

#include "infer_shape_context_faker.h"
#include "op_impl_registry.h"

#include "../../../op_graph/fused_linear_silu_proto.h"

class FusedLinearSiluInferShapeTest : public testing::Test {};

TEST_F(FusedLinearSiluInferShapeTest, infer_shape_success)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedLinearSilu")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = {2, 256};
    gert::Shape weightShape = {4096, 256};
    gert::Shape biasShape = {4096};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(3, 1)
        .IrInstanceNum({1})
        .InputShapes({&xShape, &weightShape, &biasShape})
        .OutputShapes({&yShape})
        .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto outputShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    EXPECT_EQ(outputShape->GetDimNum(), 2);
    EXPECT_EQ(outputShape->GetDim(0), 2);
    EXPECT_EQ(outputShape->GetDim(1), 4096);
}

TEST_F(FusedLinearSiluInferShapeTest, infer_shape_invalid_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedLinearSilu")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = {2, 4, 256};
    gert::Shape weightShape = {4096, 256};
    gert::Shape biasShape = {4096};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(3, 1)
        .IrInstanceNum({1})
        .InputShapes({&xShape, &weightShape, &biasShape})
        .OutputShapes({&yShape})
        .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
