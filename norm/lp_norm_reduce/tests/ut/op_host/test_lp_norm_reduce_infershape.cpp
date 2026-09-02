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
 * \file test_lp_norm_reduce_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>

#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "graph/operator_reg.h"
#include "op_graph/op_nn_proto_extend.h"

class LpNormReduceProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LpNormReduce Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LpNormReduce Proto Test TearDown" << std::endl; }
};

namespace {
void DoInferShapeCase(const std::vector<int64_t>& inputShape, const std::vector<int64_t>& axes, bool keepdim,
                      const std::vector<int64_t>& expectShape, ge::graphStatus expectStatus = ge::GRAPH_SUCCESS)
{
    ge::TensorDesc xDesc;
    xDesc.SetShape(ge::Shape(inputShape));
    xDesc.SetOriginShape(ge::Shape(inputShape));
    xDesc.SetDataType(ge::DT_FLOAT);
    xDesc.SetFormat(ge::FORMAT_ND);
    xDesc.SetOriginFormat(ge::FORMAT_ND);

    ge::op::LpNormReduce op;
    ASSERT_EQ(op.UpdateInputDesc("x", xDesc), ge::GRAPH_SUCCESS);
    op.SetAttr("p", static_cast<int64_t>(2));
    op.SetAttr("axes", axes);
    op.SetAttr("keepdim", keepdim);
    op.SetAttr("epsilon", static_cast<float>(1e-12));
    Runtime2TestParam param{{"p", "axes", "keepdim", "epsilon"}};

    ASSERT_EQ(InferShapeTest(op, param), expectStatus);
    if (expectStatus != ge::GRAPH_SUCCESS) {
        return;
    }
    auto outputDesc = op.GetOutputDescByName("y");
    EXPECT_EQ(outputDesc.GetShape().GetDims(), expectShape);
}
} // namespace

// axes 为空列表 + keepdim=false: 全轴归约, 输出 rank-0 标量
TEST_F(LpNormReduceProto, empty_axes_no_keepdim_scalar) { DoInferShapeCase({3, 4, 5}, {}, false, {}); }

// axes 为空列表 + keepdim=true: 全轴归约, 每轴保留为 1
TEST_F(LpNormReduceProto, empty_axes_keepdim_all_ones) { DoInferShapeCase({3, 4, 5}, {}, true, {1, 1, 1}); }

// 单轴归约 + keepdim=false: 删除该轴
TEST_F(LpNormReduceProto, single_axis_no_keepdim) { DoInferShapeCase({3, 4, 5}, {1}, false, {3, 5}); }

// 单轴归约 + keepdim=true: 该轴置 1
TEST_F(LpNormReduceProto, single_axis_keepdim) { DoInferShapeCase({3, 4, 5}, {1}, true, {3, 1, 5}); }

// 负轴按 axis + rank 折算
TEST_F(LpNormReduceProto, negative_axis) { DoInferShapeCase({3, 4, 5}, {-1}, true, {3, 4, 1}); }

// 不连续多轴归约
TEST_F(LpNormReduceProto, multi_non_contiguous_axes) { DoInferShapeCase({2, 3, 4, 5}, {0, 2}, false, {3, 5}); }

// 重复轴与去重后的结果一致
TEST_F(LpNormReduceProto, duplicated_axes) { DoInferShapeCase({2, 3, 4}, {1, 1, -2}, false, {2, 4}); }

// 动态 shape: -1 维透传
TEST_F(LpNormReduceProto, dynamic_shape_passthrough) { DoInferShapeCase({-1, 4, -1}, {1}, false, {-1, -1}); }

// 动态 rank(-2): 输出同样是 unknown rank
TEST_F(LpNormReduceProto, unknown_rank_passthrough) { DoInferShapeCase({-2}, {}, false, {-2}); }

// 空 Tensor: 非归约轴的 0 维透传
TEST_F(LpNormReduceProto, empty_tensor_shape) { DoInferShapeCase({0, 4}, {1}, false, {0}); }

// 1D 全轴归约
TEST_F(LpNormReduceProto, rank1_all_reduce) { DoInferShapeCase({128}, {0}, false, {}); }

// axes 必须落在 [-rank, rank) 内，正向和负向越界均拒绝
TEST_F(LpNormReduceProto, axes_out_of_range_rejected)
{
    DoInferShapeCase({2, 3, 4}, {3}, false, {}, ge::GRAPH_FAILED);
    DoInferShapeCase({2, 3, 4}, {-4}, false, {}, ge::GRAPH_FAILED);
}

// LpNormReduce 仅支持 rank 0~8
TEST_F(LpNormReduceProto, rank_above_eight_rejected)
{
    DoInferShapeCase({1, 1, 1, 1, 1, 1, 1, 1, 1}, {}, false, {}, ge::GRAPH_FAILED);
}

// unknown dim 仅允许 -1；非法负维无论是否被归约都不能被透传或掩盖
TEST_F(LpNormReduceProto, invalid_negative_dimension_rejected)
{
    DoInferShapeCase({2, -3, 4}, {2}, false, {}, ge::GRAPH_FAILED);
    DoInferShapeCase({2, -3, 4}, {1}, false, {}, ge::GRAPH_FAILED);
}

// 注册回调的空上下文保护是框架防御分支，直接调用验证其返回失败而不解引用空指针
TEST_F(LpNormReduceProto, registered_callbacks_reject_null_context)
{
    const auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduce");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    EXPECT_EQ(opImpl->infer_shape(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}

// 输出 dtype 恒等于输入 dtype
TEST_F(LpNormReduceProto, infer_datatype_same_as_input)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduce"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduce")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType inputRef = ge::DT_FLOAT16;
    ge::DataType outputRef = ge::DT_FLOAT16;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(1)
                             .NodeIoNum(1, 1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&inputRef})
                             .OutputDataTypes({&outputRef})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
