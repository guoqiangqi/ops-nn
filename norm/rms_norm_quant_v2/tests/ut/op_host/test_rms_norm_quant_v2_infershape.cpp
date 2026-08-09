/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "../../../op_graph/rms_norm_quant_v2_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class RmsNormQuantV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormQuantV2 Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormQuantV2 Proto Test TearDown" << std::endl; }
};

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_0)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({8}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({8}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 1, 8};
    std::vector<int64_t> expected_x_shape = {4, 1, 8};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_1)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 1, 16};
    std::vector<int64_t> expected_x_shape = {4, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_2)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({16, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {16, 1, 16};
    std::vector<int64_t> expected_x_shape = {16, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_3)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 32, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 32, 1, 16};
    std::vector<int64_t> expected_x_shape = {4, 32, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, InferShape_int4_odd_x_last_dim_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({127}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV2, InferShape_int4_odd_gamma_last_dim_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({128}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

// scalar 输入在 tiling 中会被 EnsureNotScalar 归一成 {1}，逻辑末维为奇数，INT4 打包路径必须拒绝
TEST_F(RmsNormQuantV2, InferShape_int4_scalar_x_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

// 非 INT4 输出时 scalar 仍然合法，确认上面的拒绝没有误伤
TEST_F(RmsNormQuantV2, InferShape_int8_scalar_accepted)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT8));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

// beta 是 IR 序号 6 的可选输入，中间的 scales2 / zero_points1 / zero_points2 缺省。
// 公共桩 InferShapeTest 按 op.GetInputsSize() 建 context，表达不了"6 号位有实例、3/4/5 号位没有"
// （它调的 IrInstanceNum 单参重载是空实现，传进去的 irnum 会被丢掉），所以这里直接搭 context。
TEST_F(RmsNormQuantV2, InferShape_int4_odd_beta_last_dim_rejected)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::StorageShape xShape = {{4, 128}, {4, 128}};
    gert::StorageShape gammaShape = {{128}, {128}};
    gert::StorageShape scales1Shape = {{128}, {128}};
    gert::StorageShape betaShape = {{127}, {127}};
    gert::StorageShape y1Shape;
    gert::StorageShape y2Shape;

    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("RmsNormQuantV2")
                             .IrInputNum(7)
                             .NodeIoNum(4, 2)
                             .IrInstanceNum({1, 1, 1, 0, 0, 0, 1}, {1, 1})
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT4, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT4, ge::FORMAT_ND, ge::FORMAT_ND)
                             // 属性按追加顺序定槽位，必须与 OpDef 一致：epsilon(0) / div_mode(1) / dst_type(2)
                             .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                                         {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"dst_type",
                                          Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_INT4))}})
                             .InputShapes({&xShape, &gammaShape, &scales1Shape, &betaShape})
                             .OutputShapes({&y1Shape, &y2Shape})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_4)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 64, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 64, 16};
    std::vector<int64_t> expected_x_shape = {4, 64, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}
