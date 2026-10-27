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
#include "base/err_msg.h"
#include "../../../op_host/op_api/scatter_add_with_sorted.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor_test_hook.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/error_code_test_util.h"

namespace {
thread_local bool failLauncher = false;
thread_local size_t launcherCalls = 0;

aclnnStatus LaunchForTest(const char* name, uint32_t, aclOpExecutor*, op::OpArgContext* args)
{
    EXPECT_STREQ(name, "ScatterAddWithSorted");
    ++launcherCalls;
    op::DestroyOpArgContext(args);
    if (failLauncher) {
        const std::vector<const char*> keys = {"opName", "reason"};
        const std::vector<const char*> values = {"ScatterAddWithSorted",
                                                 "injected lower-layer Tiling failure; rc=561000"};
        REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

class ScatterAddWithSortedApiErrors : public testing::Test {
protected:
    op::SocVersionManager socVersion_{op::SocVersion::ASCEND910B};

    void SetUp() override
    {
        failLauncher = false;
        launcherCalls = 0;
        SetAiCoreLauncherTestHook(LaunchForTest);
        (void)ut_util::ConsumeErrorMessage();
    }
    void TearDown() override { SetAiCoreLauncherTestHook(nullptr); }
};
} // namespace

TEST_F(ScatterAddWithSortedApiErrors, launcher_failure_preserves_lower_layer_first_error)
{
    auto executor = CREATE_EXECUTOR();
    auto* var = executor->AllocTensor(op::Shape{16, 8}, op::DataType::DT_FLOAT);
    auto* value = executor->AllocTensor(op::Shape{2, 8}, op::DataType::DT_FLOAT);
    auto* indices = executor->AllocTensor(op::Shape{2}, op::DataType::DT_INT32);
    ASSERT_NE(var, nullptr);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(indices, nullptr);
    failLauncher = true;
    EXPECT_EQ(l0op::ScatterAddWithSorted(var, value, indices, nullptr, "add", executor.get()), nullptr);
    EXPECT_EQ(launcherCalls, 1U);
    ut_util::ExpectSingleError("EZ1008", {"ScatterAddWithSorted", "lower-layer Tiling failure", "rc=561000"});
}

TEST_F(ScatterAddWithSortedApiErrors, successful_launcher_preserves_output_alias)
{
    auto executor = CREATE_EXECUTOR();
    auto* var = executor->AllocTensor(op::Shape{16, 8}, op::DataType::DT_FLOAT);
    auto* value = executor->AllocTensor(op::Shape{2, 8}, op::DataType::DT_FLOAT);
    auto* indices = executor->AllocTensor(op::Shape{2}, op::DataType::DT_INT32);
    ASSERT_NE(var, nullptr);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(indices, nullptr);
    EXPECT_EQ(l0op::ScatterAddWithSorted(var, value, indices, nullptr, "add", executor.get()), var);
    EXPECT_EQ(launcherCalls, 1U);
    EXPECT_TRUE(ut_util::ConsumeErrorMessage().empty());
}
