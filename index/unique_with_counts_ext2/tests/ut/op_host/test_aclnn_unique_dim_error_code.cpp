/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_unique_dim.h"

#include "base/err_mgr.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

namespace {
extern "C" {
int32_t ErrMgrInitWeak(error_message::ErrorMessageMode mode) asm(
    "_ZN13error_message10ErrMgrInitENS_16ErrorMessageModeE") __attribute__((weak));
error_message::unique_const_char_array GetErrMgrErrorMessageWeak() asm("_ZN13error_message21GetErrMgrErrorMessageEv")
    __attribute__((weak));
vector<error_message::ErrMsgRawItem> GetErrMgrRawErrorMessagesWeak() asm(
    "_ZN13error_message25GetErrMgrRawErrorMessagesEv") __attribute__((weak));
}
} // namespace

class l2_unique_dim_error_code_test : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_NE(ErrMgrInitWeak, nullptr) << "liberror_manager.so is not loaded";
        ASSERT_NE(GetErrMgrErrorMessageWeak, nullptr) << "GetErrMgrErrorMessage is unavailable";
        ASSERT_NE(GetErrMgrRawErrorMessagesWeak, nullptr) << "GetErrMgrRawErrorMessages is unavailable";
    }

    static void ClearErrorMessages()
    {
        (void)ErrMgrInitWeak(error_message::ErrorMessageMode::INTERNAL_MODE);
        (void)GetErrMgrErrorMessageWeak();
        (void)GetErrMgrRawErrorMessagesWeak();
    }

    static string RawItemToString(const error_message::ErrMsgRawItem& item)
    {
        string text;
        if (item.error_id != nullptr) {
            text += item.error_id.get();
        }
        if (item.error_message != nullptr) {
            text += " ";
            text += item.error_message.get();
        }
        for (size_t i = 0; i < item.args_key.size(); ++i) {
            if (item.args_key[i] == nullptr) {
                continue;
            }
            text += " ";
            text += item.args_key[i].get();
            text += "=";
            if (i < item.args_value.size() && item.args_value[i] != nullptr) {
                text += item.args_value[i].get();
            }
        }
        return text;
    }

    static string RawItemsToString(const vector<error_message::ErrMsgRawItem>& items)
    {
        string text;
        for (const auto& item : items) {
            text += RawItemToString(item);
            text += "\n";
        }
        return text;
    }

    static void ExpectErrorCode(const string& code, const vector<string>& fields)
    {
        const auto items = GetErrMgrRawErrorMessagesWeak();
        const string dump = RawItemsToString(items);
        size_t expectedCodeCount = 0;
        size_t formalCodeCount = 0;
        bool allFieldsFound = false;
        for (const auto& item : items) {
            if (item.error_id == nullptr) {
                continue;
            }
            const string errorId = item.error_id.get();
            if (errorId.rfind("EZ", 0) == 0) {
                ++formalCodeCount;
            }
            if (errorId != code) {
                continue;
            }
            ++expectedCodeCount;
            const string text = RawItemToString(item);
            allFieldsFound = true;
            for (const auto& field : fields) {
                if (text.find(field) == string::npos) {
                    allFieldsFound = false;
                    break;
                }
            }
        }
        EXPECT_EQ(expectedCodeCount, 1U) << dump;
        EXPECT_EQ(formalCodeCount, 1U) << dump;
        EXPECT_TRUE(allFieldsFound) << "expect code " << code << " with required fields, raw messages:\n" << dump;
    }
};

TEST_F(l2_unique_dim_error_code_test, null_self_reports_ez0004)
{
    auto valueOut = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(nullptr, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
    ExpectErrorCode("EZ0004", {"aclnnUniqueDim", "self"});
}

TEST_F(l2_unique_dim_error_code_test, null_workspace_outputs_report_ez0004)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ClearErrorMessages();
    EXPECT_EQ(aclnnUniqueDimGetWorkspaceSize(nullptr, true, true, 0, nullptr, nullptr, nullptr, nullptr, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    ExpectErrorCode("EZ0004", {"aclnnUniqueDim", "workspaceSize"});

    ClearErrorMessages();
    EXPECT_EQ(
        aclnnUniqueDimGetWorkspaceSize(nullptr, true, true, 0, nullptr, nullptr, nullptr, &workspaceSize, nullptr),
        ACLNN_ERR_PARAM_NULLPTR);
    ExpectErrorCode("EZ0004", {"aclnnUniqueDim", "executor"});
}

TEST_F(l2_unique_dim_error_code_test, unsupported_self_dtype_reports_ez0020)
{
    auto self = TensorDesc({2, 5}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto valueOut = TensorDesc({2, 5}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0020", {"aclnnUniqueDim", "self", "COMPLEX64", "dtype must be one of"});
}

TEST_F(l2_unique_dim_error_code_test, invalid_inverse_dtype_reports_ez0019)
{
    auto self = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOut = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0019", {"aclnnUniqueDim", "inverseOut", "INT8", "int64"});
}

TEST_F(l2_unique_dim_error_code_test, invalid_counts_dtype_reports_ez0019)
{
    auto self = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOut = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0019", {"aclnnUniqueDim", "countsOut", "FLOAT", "int64"});
}

TEST_F(l2_unique_dim_error_code_test, mismatched_value_dtype_reports_ez0021)
{
    auto self = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOut = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0021", {"aclnnUniqueDim", "self, valueOut", "FLOAT", "FLOAT16"});
}

TEST_F(l2_unique_dim_error_code_test, oversized_rank_reports_ez0012)
{
    const vector<int64_t> shape(10, 1);
    auto self = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOut = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 0), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0012", {"aclnnUniqueDim", "self", "10", "must not exceed 8"});
}

TEST_F(l2_unique_dim_error_code_test, invalid_dim_reports_ez0024)
{
    auto self = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOut = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inverseOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto countsOut = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUniqueDim, INPUT(self, true, true, 2), OUTPUT(valueOut, inverseOut, countsOut));

    ClearErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    ExpectErrorCode("EZ0024", {"aclnnUniqueDim", "dim", "2", "[-2, 1]"});
}
