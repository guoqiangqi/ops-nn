/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForL2Normalize(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
gert::ContextHolder<gert::InferDataTypeContext> BuildContext(ge::DataType inputType)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("L2Normalize").OpName("L2Normalize");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, inputType, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    return builder.Build();
}

} // namespace

TEST(L2NormalizeGraphInfer, CopiesInputDataType)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        auto holder = BuildContext(dtype);
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
        ASSERT_EQ(ops::InferDataTypeForL2Normalize(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
        EXPECT_EQ(ops::InferDataTypeForL2Normalize(context), ge::GRAPH_SUCCESS);
    }
}

TEST(L2NormalizeGraphInfer, RejectsConflictingDeclaredDataType)
{
    auto holder = BuildContext(ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeForL2Normalize(context), ge::GRAPH_FAILED);
}

TEST(L2NormalizeGraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataTypeForL2Normalize(nullptr), ge::GRAPH_FAILED);
}
