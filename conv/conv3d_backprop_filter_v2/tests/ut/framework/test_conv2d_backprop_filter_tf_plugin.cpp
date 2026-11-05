/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <base/err_mgr.h>
#include <base/err_msg.h>
#include "../../../framework/conv2d_backprop_filter_tf_plugin.cpp"

TEST(OwnerTfFilter2D, MissingRequiredSlotSingleFirstReport)
{
    ge::Operator source("OwnerTfSource", "OwnerTfSourceType");
    ge::Operator target("OwnerTfTarget", "OwnerTfTargetType");
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(domi::ParseParamsConv2DBackpropFilter(source, target), domi::FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "E18888");
    ASSERT_NE(errors[0].error_message, nullptr);
    EXPECT_NE(std::string(errors[0].error_message.get()).find("index"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
