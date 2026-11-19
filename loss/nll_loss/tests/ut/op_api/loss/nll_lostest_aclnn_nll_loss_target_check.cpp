/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/target_value_range.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;
using namespace op;

// ValidateTargetValues 是纯 host 校验函数（target 值域 [0, nClasses)，ignoreIndex 豁免）。
// UT 环境无 device 数据，aclrtMemcpy 回读入口（CheckTargetValueRange）会降级跳过，
// 因此这里直接单测纯 host 部分，覆盖三 dtype 与各分支。
class nll_loss_target_check_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "nll_loss_target_check_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "nll_loss_target_check_test TearDown" << endl; }
};

TEST_F(nll_loss_target_check_test, int64_all_valid)
{
    std::vector<int64_t> targets = {0, 2, 4, 1, 3};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, int64_negative_out_of_bounds)
{
    std::vector<int64_t> targets = {1, -1, 2};
    EXPECT_FALSE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, int64_too_large_out_of_bounds)
{
    std::vector<int64_t> targets = {1, 5, 2};
    EXPECT_FALSE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, int64_ignore_index_exempt)
{
    std::vector<int64_t> targets = {0, -100, 4};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, int64_custom_ignore_index_exempt)
{
    std::vector<int64_t> targets = {0, 7, 4};
    EXPECT_TRUE(ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 5, 7));
}

TEST_F(nll_loss_target_check_test, int32_all_valid)
{
    std::vector<int32_t> targets = {0, 3, 2, 1};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT32, 4, -100));
}

TEST_F(nll_loss_target_check_test, int32_out_of_bounds)
{
    std::vector<int32_t> targets = {0, -2, 2};
    EXPECT_FALSE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT32, 4, -100));
}

TEST_F(nll_loss_target_check_test, uint8_all_valid)
{
    std::vector<uint8_t> targets = {0, 3, 1, 2};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_UINT8, 4, -100));
}

TEST_F(nll_loss_target_check_test, uint8_out_of_bounds)
{
    std::vector<uint8_t> targets = {0, 4, 2};
    EXPECT_FALSE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_UINT8, 4, -100));
}

TEST_F(nll_loss_target_check_test, empty_target_passes)
{
    std::vector<int64_t> targets = {0};
    EXPECT_TRUE(ValidateTargetValues(targets.data(), 0, DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, null_buffer_passes)
{
    EXPECT_TRUE(ValidateTargetValues(nullptr, 3, DataType::DT_INT64, 5, -100));
}

TEST_F(nll_loss_target_check_test, non_positive_classes_passes)
{
    std::vector<int64_t> targets = {0, 1};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_INT64, 0, -100));
}

TEST_F(nll_loss_target_check_test, unsupported_dtype_passes)
{
    std::vector<float> targets = {0.0f, 1.0f};
    EXPECT_TRUE(
        ValidateTargetValues(targets.data(), static_cast<int64_t>(targets.size()), DataType::DT_FLOAT, 5, -100));
}
