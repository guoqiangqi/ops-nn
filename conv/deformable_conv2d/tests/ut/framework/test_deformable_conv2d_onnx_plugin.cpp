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
#include "base/err_mgr.h"
#include "../../../framework/deformable_conv2d_onnx_plugin.cpp"

namespace {
void AddOnnxIntList(ge::onnx::NodeProto& node, const char* name, const std::vector<int64_t>& values)
{
    auto attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(ge::onnx::AttributeProto::INTS);
    for (auto value : values) {
        attr->add_ints(value);
    }
}
} // namespace

TEST(OwnerOnnxErrorCodeCoverage, RequiredModelAttributesSingleFirstReport)
{
    for (bool hasStrides : {false, true}) {
        ge::onnx::NodeProto node;
        node.set_name("deformable");
        node.add_input("x");
        node.add_input("weight");
        node.add_input("offset");
        node.add_output("y");
        if (hasStrides) {
            AddOnnxIntList(node, "strides", {1, 1, 1, 1});
        }
        ge::Operator dest("deformable", "DeformableConv2D");
        (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
        (void)error_message::GetErrMgrRawErrorMessages();
        EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(&node, dest), domi::FAILED);
        const auto errors = error_message::GetErrMgrRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        ASSERT_NE(errors[0].error_id, nullptr);
        EXPECT_STREQ(errors[0].error_id.get(), "EZ0004");
        ASSERT_NE(errors[0].error_message, nullptr);
        const std::string message(errors[0].error_message.get());
        EXPECT_NE(message.find("DeformableConv2D"), std::string::npos) << message;
        EXPECT_NE(message.find(hasStrides ? "paddings" : "strides"), std::string::npos) << message;
        EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    }
}

TEST(OwnerOnnxErrorCodeCoverage, ValidModelDoesNotReportError)
{
    ge::onnx::NodeProto node;
    node.set_name("deformable");
    node.add_input("x");
    node.add_input("weight");
    node.add_input("offset");
    node.add_output("y");
    AddOnnxIntList(node, "strides", {1, 1, 1, 1});
    AddOnnxIntList(node, "paddings", {0, 0, 0, 0});
    ge::Operator dest("deformable", "DeformableConv2D");
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(&node, dest), domi::SUCCESS);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
