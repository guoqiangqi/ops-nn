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
 *        InferDataType 只做 dtype 推导透传（FP16/FP32 放行并透传到输出）；
 *        dtype 白名单校验由 tiling 门承载（EZ0019，
 *        test_celu_tiling.cpp dtype 负例在位看护）。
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
