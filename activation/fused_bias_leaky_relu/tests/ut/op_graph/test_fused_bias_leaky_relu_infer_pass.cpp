/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_bias_leaky_relu_infer_pass.cpp
 * \brief FusedBiasLeakyRelu InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeFusedBiasLeakyRelu(gert::InferDataTypeContext* context);
}

namespace {
void RunFusedBiasLeakyReluInferDataType(ge::DataType xDtype, ge::DataType biasDtype, ge::graphStatus expectedStatus)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("FusedBiasLeakyRelu");
    builder.OpName("FusedBiasLeakyRelu");
    builder.IONum(2, 1);
    builder.InputTensorDesc(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeFusedBiasLeakyRelu(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        // y dtype = x dtype 推导(README 约束第 1 条: 三者一致)
        EXPECT_EQ(context->GetOutputDataType(0), xDtype);
    }
}
} // namespace

TEST(FusedBiasLeakyReluGraphInfer, InferDataTypeFloat)
{
    RunFusedBiasLeakyReluInferDataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

TEST(FusedBiasLeakyReluGraphInfer, InferDataTypeFloat16)
{
    RunFusedBiasLeakyReluInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::GRAPH_SUCCESS);
}

// FR-003: x dtype 白名单外(x=INT32),InferDataType 应拒绝
TEST(FusedBiasLeakyReluGraphInfer, InferDataTypeXUnsupportedRejected)
{
    RunFusedBiasLeakyReluInferDataType(ge::DT_INT32, ge::DT_INT32, ge::GRAPH_FAILED);
}

// FR-003: bias dtype 白名单外(bias=INT32/x=FLOAT),应拒绝
TEST(FusedBiasLeakyReluGraphInfer, InferDataTypeBiasUnsupportedRejected)
{
    RunFusedBiasLeakyReluInferDataType(ge::DT_FLOAT, ge::DT_INT32, ge::GRAPH_FAILED);
}

// FR-003: x/bias dtype 不一致(x=FLOAT/bias=FLOAT16,均在白名单内),应拒绝
TEST(FusedBiasLeakyReluGraphInfer, InferDataTypeMismatchRejected)
{
    RunFusedBiasLeakyReluInferDataType(ge::DT_FLOAT, ge::DT_FLOAT16, ge::GRAPH_FAILED);
}
