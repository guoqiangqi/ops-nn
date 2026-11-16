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
 * \file test_smooth_l1_loss_grad_infer_pass.cpp
 * \brief SmoothL1LossGrad InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataType4SmoothL1LossGrad(gert::InferDataTypeContext* context);
}

namespace {
void RunInferDataType(ge::DataType predictDtype, ge::DataType labelDtype, ge::DataType doutDtype,
                      ge::graphStatus expectedStatus, ge::DataType expectedOutputDtype)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("SmoothL1LossGrad");
    builder.OpName("SmoothL1LossGrad");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, predictDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, labelDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, doutDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataType4SmoothL1LossGrad(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetOutputDataType(0), expectedOutputDtype);
    }
}
} // namespace

TEST(SmoothL1LossGradGraphInfer, InferDataTypeConsistentFp32)
{
    RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS, ge::DT_FLOAT);
}

TEST(SmoothL1LossGradGraphInfer, InferDataTypeConsistentFp16)
{
    RunInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::GRAPH_SUCCESS, ge::DT_FLOAT16);
}

TEST(SmoothL1LossGradGraphInfer, InferDataTypeConsistentBf16)
{
    RunInferDataType(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::GRAPH_SUCCESS, ge::DT_BF16);
}

TEST(SmoothL1LossGradGraphInfer, InferDataTypeLabelMismatchRejected)
{
    RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::GRAPH_FAILED, ge::DT_UNDEFINED);
}

TEST(SmoothL1LossGradGraphInfer, InferDataTypeDoutMismatchRejected)
{
    RunInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::GRAPH_FAILED, ge::DT_UNDEFINED);
}
