/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lp_norm_reduce_v2_infershape.cpp
 * \brief LpNormReduceV2 infershape unit test
 */

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "infer_shape_context_faker.h"
#include "op_impl_registry.h"
#include "register/op_impl_registry.h"

namespace {

struct InferCase {
    gert::Shape xShape = {4, 6, 5, 9};
    std::vector<int64_t> axes = {3};
    bool keepdim = false;
};

struct InferResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    gert::Shape yShape;
};

// 属性按 [p, axes, keepdim] 位置序注入（faker 按位置匹配 GetAttrPointer/GetListInt 下标）
InferResult RunInferShape(const InferCase& testCase)
{
    gert::Shape* xShape = const_cast<gert::Shape*>(&testCase.xShape);
    gert::InferShapeContextFaker faker;
    faker.SetOpType("LpNormReduceV2").NodeIoNum(1, 1).IrInstanceNum({1U}, {1U}).InputShapes({xShape});
    faker.NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.Attr("p", 2.0f);
    faker.Attr("axes", testCase.axes);
    faker.Attr("keepdim", testCase.keepdim);

    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    InferResult result;
    if (context == nullptr) {
        return result;
    }
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduceV2");
    if (opImpl == nullptr || opImpl->infer_shape == nullptr) {
        return result;
    }
    result.status = opImpl->infer_shape(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.yShape = *context->GetOutputShape(0);
    }
    return result;
}

class LpNormReduceV2InferShapeTest : public ::testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// 尾部轴归约：keepdim=false 删除归约维
TEST_F(LpNormReduceV2InferShapeTest, suffix_axis_keepdim_false)
{
    InferCase c;
    c.axes = {3};
    c.keepdim = false;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 3U);
    EXPECT_EQ(r.yShape.GetDim(0), 4);
    EXPECT_EQ(r.yShape.GetDim(1), 6);
    EXPECT_EQ(r.yShape.GetDim(2), 5);
}

// keepdim=true：归约维保留为 1
TEST_F(LpNormReduceV2InferShapeTest, suffix_axis_keepdim_true)
{
    InferCase c;
    c.axes = {3};
    c.keepdim = true;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 4U);
    EXPECT_EQ(r.yShape.GetDim(0), 4);
    EXPECT_EQ(r.yShape.GetDim(3), 1);
}

// 中间轴归约：非归约维原样保留
TEST_F(LpNormReduceV2InferShapeTest, middle_axis)
{
    InferCase c;
    c.axes = {1};
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 3U);
    EXPECT_EQ(r.yShape.GetDim(0), 4);
    EXPECT_EQ(r.yShape.GetDim(1), 5);
    EXPECT_EQ(r.yShape.GetDim(2), 9);
}

// 多轴归约
TEST_F(LpNormReduceV2InferShapeTest, multi_axes)
{
    InferCase c;
    c.axes = {1, 2};
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 2U);
    EXPECT_EQ(r.yShape.GetDim(0), 4);
    EXPECT_EQ(r.yShape.GetDim(1), 9);
}

// 负轴折算：-1 等价 rank-1
TEST_F(LpNormReduceV2InferShapeTest, negative_axis_folds_by_rank)
{
    InferCase c;
    c.axes = {-1};
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 3U);
    EXPECT_EQ(r.yShape.GetDim(2), 5);
}

// 空 axes = 全轴归约：keepdim=false 输出 rank-0 标量（GE 侧物化 [1]）
TEST_F(LpNormReduceV2InferShapeTest, empty_axes_all_reduce_scalar)
{
    InferCase c;
    c.axes = {};
    c.keepdim = false;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.yShape.GetDimNum(), 0U);
}

// 空 axes + keepdim=true：全部维保留为 1
TEST_F(LpNormReduceV2InferShapeTest, empty_axes_keepdim_true)
{
    InferCase c;
    c.axes = {};
    c.keepdim = true;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 4U);
    EXPECT_EQ(r.yShape.GetDim(0), 1);
    EXPECT_EQ(r.yShape.GetDim(3), 1);
}

// 轴越界拒绝
TEST_F(LpNormReduceV2InferShapeTest, rejects_axis_out_of_range)
{
    InferCase c;
    c.axes = {4};
    const auto r = RunInferShape(c);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// 负轴超出 [-rank, rank) 拒绝
TEST_F(LpNormReduceV2InferShapeTest, rejects_negative_axis_out_of_range)
{
    InferCase c;
    c.axes = {-5};
    const auto r = RunInferShape(c);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// rank 超 8 拒绝
TEST_F(LpNormReduceV2InferShapeTest, rejects_rank_gt8)
{
    InferCase c;
    c.xShape = gert::Shape({1, 1, 1, 1, 1, 1, 1, 1, 1});
    c.axes = {8};
    const auto r = RunInferShape(c);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// rank-0 标量 + 空 axes：全归约输出 rank-0
TEST_F(LpNormReduceV2InferShapeTest, rank0_empty_axes)
{
    InferCase c;
    c.xShape = gert::Shape({});
    c.axes = {};
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.yShape.GetDimNum(), 0U);
}

// rank-1 + 轴 0：全归约 keepdim=false 输出 rank-0
TEST_F(LpNormReduceV2InferShapeTest, rank1_axis0)
{
    InferCase c;
    c.xShape = gert::Shape({1024});
    c.axes = {0};
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.yShape.GetDimNum(), 0U);
}

// 动态 rank（GE -2 语义：shape 恰为 [-2]）：任意 axes 均透传未知 rank [-2]，不做越界校验
TEST_F(LpNormReduceV2InferShapeTest, unknown_rank_propagates_minus2)
{
    InferCase c;
    c.xShape = gert::Shape({-2});
    c.axes = {1};
    c.keepdim = false;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 1U);
    EXPECT_EQ(r.yShape.GetDim(0), -2);
}

// 未知 rank + 空 axes（全归约）：rank 未知同样透传 [-2]
TEST_F(LpNormReduceV2InferShapeTest, unknown_rank_empty_axes)
{
    InferCase c;
    c.xShape = gert::Shape({-2});
    c.axes = {};
    c.keepdim = false;
    const auto r = RunInferShape(c);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.yShape.GetDimNum(), 1U);
    EXPECT_EQ(r.yShape.GetDim(0), -2);
}

} // namespace
