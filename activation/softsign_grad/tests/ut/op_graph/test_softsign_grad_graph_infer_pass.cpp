/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../op_graph/softsign_grad_proto.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace ops {
ge::graphStatus InferDataType4SoftsignGrad(gert::InferDataTypeContext* context);
}

namespace {
void CheckInvalidDtypes(ge::DataType gradients, ge::DataType features, const char* code, const char* detail)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("SoftsignGrad").OpName("softsign_grad_dtype").IONum(2, 1);
    builder.InputTensorDesc(0, gradients, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, features, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(ops::InferDataType4SoftsignGrad(holder.GetContext()), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, code);
    EXPECT_NE(errors[0].error_message.find("gradients"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find(detail), std::string::npos) << errors[0].error_message;
}

TEST(SoftsignGradInferDataType, rejects_unsupported_gradients)
{
    CheckInvalidDtypes(ge::DT_INT32, ge::DT_INT32, "EZ0020", "INT32");
}

TEST(SoftsignGradInferDataType, rejects_mixed_dtypes)
{
    CheckInvalidDtypes(ge::DT_FLOAT16, ge::DT_FLOAT, "EZ0021", "features");
}

void CheckGraphInputs(const ge::Shape& gradients, const ge::Shape& features, ge::DataType featuresType,
                      const char* expectedCode, const char* detail)
{
    SCOPED_TRACE(::testing::PrintToString(gradients.GetDims()) + " and " +
                 ::testing::PrintToString(features.GetDims()));
    ge::op::SoftsignGrad op("softsign_grad_verifier_test");
    ASSERT_EQ(op.UpdateInputDesc("gradients", ge::TensorDesc(gradients, ge::FORMAT_ND, ge::DT_FLOAT)),
              ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.UpdateInputDesc("features", ge::TensorDesc(features, ge::FORMAT_ND, featuresType)),
              ge::GRAPH_SUCCESS);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    const auto status = op.VerifyAllAttr(true);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    if (expectedCode == nullptr) {
        EXPECT_EQ(status, ge::GRAPH_SUCCESS);
        EXPECT_TRUE(errors.empty()) << (errors.empty() ? "" : errors[0].error_message);
        return;
    }
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, expectedCode) << errors[0].error_message;
    EXPECT_NE(errors[0].error_message.find(detail), std::string::npos) << errors[0].error_message;
}

TEST(SoftsignGradGraphVerify, reports_concrete_dimension_conflict)
{
    CheckGraphInputs(ge::Shape({2, 3}), ge::Shape({2, 4}), ge::DT_FLOAT, "EZ0010", "[[2,3],[2,4]]");
}

TEST(SoftsignGradGraphVerify, preserves_rank_and_type_checks)
{
    CheckGraphInputs(ge::Shape({2, 3}), ge::Shape({6}), ge::DT_FLOAT, "EZ0012", "rank of gradients (2)");
    CheckGraphInputs(ge::Shape({2, 3}), ge::Shape({2, 4}), ge::DT_FLOAT16, "EZ0021", "FLOAT16");
}

TEST(SoftsignGradGraphVerify, accepts_compatible_dynamic_and_scalar_shapes)
{
    CheckGraphInputs(ge::Shape({2, -1}), ge::Shape({2, 4}), ge::DT_FLOAT, nullptr, nullptr);
    CheckGraphInputs(ge::Shape({-2}), ge::Shape({2, 4}), ge::DT_FLOAT, nullptr, nullptr);
    CheckGraphInputs(ge::Shape(), ge::Shape(), ge::DT_FLOAT, nullptr, nullptr);
}
} // namespace
