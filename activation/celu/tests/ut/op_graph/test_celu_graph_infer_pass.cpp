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
 * \file test_celu_graph_infer_pass.cpp
 * \brief Celu InferDataType UT (op_graph 直调, mse_loss 先例形态)
 *        dtype 推断门白名单 == def.cpp 注册面镜像（FP16/FP32），
 *        越界 dtype 须被早期拒绝（GRAPH_FAILED + EZ0019 正式首报）。
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeCelu(gert::InferDataTypeContext* context);
}

namespace {
void RunCeluInferDataType(ge::DataType inDtype, ge::graphStatus expect)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Celu");
    builder.OpName("Celu");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, inDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeCelu(context), expect);
    if (expect == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetOutputDataType(0), inDtype);
    }
}
} // namespace

// 注册面内 dtype 放行并透传
TEST(CeluGraphInfer, InferDataTypeFloat) { RunCeluInferDataType(ge::DT_FLOAT, ge::GRAPH_SUCCESS); }

TEST(CeluGraphInfer, InferDataTypeFloat16) { RunCeluInferDataType(ge::DT_FLOAT16, ge::GRAPH_SUCCESS); }

// 越界 dtype 推断门拒绝（bfloat16/int64/bool）
TEST(CeluGraphInfer, InferDataTypeBfloat16Rejected) { RunCeluInferDataType(ge::DT_BF16, ge::GRAPH_FAILED); }

TEST(CeluGraphInfer, InferDataTypeInt64Rejected) { RunCeluInferDataType(ge::DT_INT64, ge::GRAPH_FAILED); }

TEST(CeluGraphInfer, InferDataTypeBoolRejected) { RunCeluInferDataType(ge::DT_BOOL, ge::GRAPH_FAILED); }
