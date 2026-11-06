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
#include <initializer_list>
#include <string>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace error_message {
void ResetCapture() __attribute__((weak));
std::string GetLastError() __attribute__((weak));
int GetReportCount() __attribute__((weak));
} // namespace error_message

class MaskedScatterInferShapeTest : public testing::Test {
protected:
    static void ResetErrorReports()
    {
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        if (error_message::ResetCapture != nullptr) {
            error_message::ResetCapture();
        }
    }

    static void ExpectSingleErrorReport(const std::string& expectedCode,
                                        const std::initializer_list<std::string>& messageParts)
    {
        const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
        if (error_message::GetLastError != nullptr && error_message::GetReportCount != nullptr &&
            error_message::GetReportCount() != 0) {
            EXPECT_EQ(error_message::GetReportCount(), 1);
            EXPECT_EQ(error_message::GetLastError(), expectedCode);
            if (error_message::ResetCapture != nullptr) {
                error_message::ResetCapture();
            }
            if (errors.empty()) {
                return;
            }
        }
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, expectedCode);
        for (const auto& part : messageParts) {
            EXPECT_NE(errors[0].error_message.find(part), std::string::npos) << errors[0].error_message;
        }
    }
};

TEST_F(MaskedScatterInferShapeTest, outputShapeFollowsInput)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaskedScatter");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape inputShape = {2, 3, 4};
    gert::Shape maskShape = {2, 3, 4};
    gert::Shape updatesShape = {7};
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&inputShape, &maskShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto inferredShape = context->GetOutputShape(0);
    ASSERT_NE(inferredShape, nullptr);
    ASSERT_EQ(inferredShape->GetDimNum(), 3U);
    EXPECT_EQ(inferredShape->GetDim(0), 2);
    EXPECT_EQ(inferredShape->GetDim(1), 3);
    EXPECT_EQ(inferredShape->GetDim(2), 4);
}

TEST_F(MaskedScatterInferShapeTest, outputDataTypeFollowsInput)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaskedScatter");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (auto inputDataType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32}) {
        SCOPED_TRACE(static_cast<int>(inputDataType));
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(3, 1)
                          .IrInstanceNum({1, 1, 1}, {1})
                          .NodeInputTd(0, inputDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, inputDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), inputDataType);
    }
}

TEST_F(MaskedScatterInferShapeTest, missingOutputReportsShapeInferenceFailure)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaskedScatter");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape inputShape = {2, 3, 4};
    gert::Shape maskShape = {2, 3, 4};
    gert::Shape updatesShape = {7};
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&inputShape, &maskShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto kernelContext = reinterpret_cast<gert::KernelContext*>(context);
    kernelContext->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);

    ResetErrorReports();
    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
    ExpectSingleErrorReport("EZ1014", {"shape inference execution failed", "Preserve the execution logs"});
}
