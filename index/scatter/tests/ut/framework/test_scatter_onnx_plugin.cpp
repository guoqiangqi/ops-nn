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
 * \file test_scatter_onnx_plugin.cpp
 * \brief Negative parsing case for NPUScatter required attribute reporting.
 */

#include <gtest/gtest.h>

#include <string>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "base/err_msg.h"
#include "../../../framework/scatter_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

namespace error_message {
// Other operator UTs may replace the reporting API with a weak capture implementation.
void ResetCapture() __attribute__((weak));
std::string GetLastError() __attribute__((weak));
int GetReportCount() __attribute__((weak));
} // namespace error_message

namespace {
// EZ0037 由 third_party/opbase 的格式注册对象提供；单算子 UT 构建时该对象可能因静态库
// 未被引用而未链入，导致宏上报被静默丢弃（同 where/gru_grad 的场景），此处显式注册兜底。
constexpr const char kEz0037ErrorMessage[] = R"json({"error_info_list":[
    {"errClass":"Operator Errors","errTitle":"Invalid_Argument",
     "ErrCode":"EZ0037",
     "ErrMessage":"Parameter %s of %s is invalid. Reason: %s.",
     "Arglist":"param_name, op_name, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the input/output tensor meets the condition."}}
]})json";

void ResetErrorReports()
{
    (void)error_message::RegisterFormatErrorMessage(kEz0037ErrorMessage, sizeof(kEz0037ErrorMessage) - 1);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    if (error_message::ResetCapture != nullptr) {
        error_message::ResetCapture();
    }
}

void ExpectSingleErrorReport(const std::string& expectedCode, const std::initializer_list<std::string>& messageParts)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    if (error_message::GetLastError != nullptr && error_message::GetReportCount != nullptr &&
        error_message::GetReportCount() != 0) {
        const auto reportCount = error_message::GetReportCount();
        const auto reportedCode = error_message::GetLastError();
        if (error_message::ResetCapture != nullptr) {
            error_message::ResetCapture();
        }
        EXPECT_EQ(reportCount, 1);
        EXPECT_EQ(reportedCode, expectedCode);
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
} // namespace

TEST(OnnxScatterPluginTest, ParseParamsNPUScatterMissingRequiredAttrDim)
{
    ge::onnx::NodeProto nodeProto;
    ge::Operator op_dest = CreateOperator("scatter");

    ResetErrorReports();
    EXPECT_EQ(domi::ParseParamsNPUScatter(&nodeProto, op_dest), domi::FAILED);
    ExpectSingleErrorReport("EZ0037", {"dim", "is invalid", "The required INT attribute 'dim' is missing"});
}
