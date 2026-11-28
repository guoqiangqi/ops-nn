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
#include "../../../framework/npu_scatter_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

void ResetErrorReports() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

void ExpectSingleErrorReport(const std::string& expectedCode, const std::initializer_list<std::string>& messageParts)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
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
    ExpectSingleErrorReport("EZ0037",
                            {"dim", "is invalid", "The required attribute 'dim' is missing from the ONNX node"});
}
