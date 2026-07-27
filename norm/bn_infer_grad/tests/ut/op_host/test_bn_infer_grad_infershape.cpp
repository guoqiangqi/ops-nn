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
 * \file test_bn_infer_grad_infershape.cpp
 * \brief BnInferGrad InferShape / InferDataType UT
 *
 * 契约（bn_infer_grad_infershape.cpp）：
 *   - x_backprop.shape = grads.shape（scale/batch_variance 沿 C 广播，不影响输出 shape）
 *   - x_backprop.dtype = grads.dtype（same_as_first_input）
 */
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/bn_infer_grad_proto.h"

class BnInferGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BnInferGrad Proto Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "BnInferGrad Proto Test TearDown" << std::endl; }
};

// ============================================================
// InferShape: x_backprop.shape 完整拷贝 grads.shape
// ============================================================

// 4D grads（NCHW 典型），scale/variance 为 [C]
TEST_F(BnInferGradInferShapeTest, BnInferGrad_infershape_4d)
{
    ge::op::BnInferGrad op;
    op.UpdateInputDesc("grads", create_desc({4, 32, 14, 14}, ge::DT_FLOAT));
    op.UpdateInputDesc("scale", create_desc({32}, ge::DT_FLOAT));
    op.UpdateInputDesc("batch_variance", create_desc({32}, ge::DT_FLOAT));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected = {4, 32, 14, 14};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expected);
}

// 2D grads
TEST_F(BnInferGradInferShapeTest, BnInferGrad_infershape_2d)
{
    ge::op::BnInferGrad op;
    op.UpdateInputDesc("grads", create_desc({8, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scale", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("batch_variance", create_desc({16}, ge::DT_FLOAT));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected = {8, 16};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expected);
}

// 5D grads（rank 上界）
TEST_F(BnInferGradInferShapeTest, BnInferGrad_infershape_5d)
{
    ge::op::BnInferGrad op;
    op.UpdateInputDesc("grads", create_desc({2, 8, 3, 5, 7}, ge::DT_BF16));
    op.UpdateInputDesc("scale", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("batch_variance", create_desc({8}, ge::DT_FLOAT));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected = {2, 8, 3, 5, 7};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expected);
}

// ============================================================
// InferDataType: x_backprop.dtype = grads.dtype
// ============================================================

static void CheckInferDataType(ge::DataType grads_dtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BnInferGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BnInferGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);

    ge::DataType grads_ref = grads_dtype;
    ge::DataType scale_ref = ge::DT_FLOAT;
    ge::DataType variance_ref = ge::DT_FLOAT;
    ge::DataType out_ref = grads_dtype;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(3)
                              .NodeIoNum(3, 1)
                              .NodeInputTd(0, grads_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, grads_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&grads_ref, &scale_ref, &variance_ref})
                              .OutputDataTypes({&out_ref})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(context->GetOutputDataType(0), grads_dtype);
}

TEST_F(BnInferGradInferShapeTest, BnInferGrad_InferDtype_fp16)
{
    CheckInferDataType(ge::DT_FLOAT16);
}

TEST_F(BnInferGradInferShapeTest, BnInferGrad_InferDtype_fp32)
{
    CheckInferDataType(ge::DT_FLOAT);
}

TEST_F(BnInferGradInferShapeTest, BnInferGrad_InferDtype_bf16)
{
    CheckInferDataType(ge::DT_BF16);
}
