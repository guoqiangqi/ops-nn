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
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "../../../op_graph/swiglu_group_grad_proto.h"

namespace {
const Runtime2TestParam kRuntimeParam{{"clamp_limit"}};

void UpdateInputGradY(ge::op::SwigluGroupGrad& op, const std::vector<int64_t>& dims, ge::DataType dtype)
{
    ge::TensorDesc desc;
    ge::Shape shape(dims);
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetOriginShape(shape);
    op.UpdateInputDesc("grad_y", desc);
}

void UpdateInputX(ge::op::SwigluGroupGrad& op, const std::vector<int64_t>& dims, ge::DataType dtype)
{
    ge::TensorDesc desc;
    ge::Shape shape(dims);
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetOriginShape(shape);
    op.UpdateInputDesc("x", desc);
}

class SwigluGroupGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SwigluGroupGradInferShapeTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SwigluGroupGradInferShapeTest TearDown" << std::endl;
    }
};

TEST_F(SwigluGroupGradInferShapeTest, infer_shape_fp16)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {8, 128, 4096}, ge::DT_FLOAT16);
    UpdateInputX(op, {8, 128, 8192}, ge::DT_FLOAT16);

    EXPECT_EQ(InferShapeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({8, 128, 8192}));
}

TEST_F(SwigluGroupGradInferShapeTest, infer_shape_bf16)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {4, 64, 1024}, ge::DT_BF16);
    UpdateInputX(op, {4, 64, 2048}, ge::DT_BF16);

    EXPECT_EQ(InferShapeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({4, 64, 2048}));
}

TEST_F(SwigluGroupGradInferShapeTest, infer_shape_fp32)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {4, 256}, ge::DT_FLOAT);
    UpdateInputX(op, {4, 512}, ge::DT_FLOAT);

    EXPECT_EQ(InferShapeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({4, 512}));
}

TEST_F(SwigluGroupGradInferShapeTest, infer_dtype_fp16)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {2, 8, 4096}, ge::DT_FLOAT16);
    UpdateInputX(op, {2, 8, 8192}, ge::DT_FLOAT16);

    EXPECT_EQ(InferDataTypeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_FLOAT16);
}

TEST_F(SwigluGroupGradInferShapeTest, infer_dtype_bf16)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {2, 8, 4096}, ge::DT_BF16);
    UpdateInputX(op, {2, 8, 8192}, ge::DT_BF16);

    EXPECT_EQ(InferDataTypeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_BF16);
}

TEST_F(SwigluGroupGradInferShapeTest, infer_dtype_fp32)
{
    ge::op::SwigluGroupGrad op;
    UpdateInputGradY(op, {2, 8, 4096}, ge::DT_FLOAT);
    UpdateInputX(op, {2, 8, 8192}, ge::DT_FLOAT);

    EXPECT_EQ(InferDataTypeTest(op, kRuntimeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_FLOAT);
}
} // namespace
