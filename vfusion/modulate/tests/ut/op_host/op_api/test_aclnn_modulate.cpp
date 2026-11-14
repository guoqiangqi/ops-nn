/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_modulate.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "base/err_mgr.h"

using namespace op;
using namespace std;

static void ExpectOptionalRankReports(const std::vector<error_message::ErrMsgRawItem>& reports,
                                      const char* expectedMessage)
{
    size_t parameterReports = 0;
    size_t missingContextReports = 0;
    size_t resourceContextReports = 0;
    for (const auto& report : reports) {
        ASSERT_NE(report.error_id, nullptr);
        ASSERT_NE(report.error_message, nullptr);
        const std::string code(report.error_id.get());
        const std::string message(report.error_message.get());
        if (code == "EZ1001") {
            ++parameterReports;
            EXPECT_EQ(message, expectedMessage);
        } else if (code == "EE1018") {
            ++missingContextReports;
            EXPECT_NE(message.find("No valid context is bound to the current thread"), std::string::npos);
        } else if (code == "EE1001") {
            ++resourceContextReports;
            EXPECT_NE(message.find("rtsGetResInCurrentThread execution failed"), std::string::npos);
        } else {
            ADD_FAILURE() << "Unexpected raw report: " << code << ": " << message;
        }
    }
    EXPECT_EQ(parameterReports, 1U);
    // CPU-only API fixtures may additionally report the separate missing-runtime-context fault.
    EXPECT_LE(missingContextReports, 1U);
    EXPECT_EQ(resourceContextReports, missingContextReports);
    EXPECT_EQ(reports.size(), 1U + missingContextReports + resourceContextReports);
}

class l2_modulate_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "aclnnModulate_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "aclnnModulate_test TearDown" << std::endl; }
};

// checkNotNull
TEST_F(l2_modulate_test, ascend910B_case_1)
{
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT((aclTensor*)nullptr, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_modulate_test, ascend910B_optional_scale_and_shift_null)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, (aclTensor*)nullptr, (aclTensor*)nullptr), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0U);
}

TEST_F(l2_modulate_test, ascend910B_optional_scale_null)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, (aclTensor*)nullptr, shift_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_modulate_test, ascend910B_optional_shift_null)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, (aclTensor*)nullptr), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_modulate_test, ascend910B_optional_all_present)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// CheckDtypeValid
TEST_F(l2_modulate_test, ascend910B_case_2)
{
    vector<aclDataType> ValidList = {ACL_FLOAT, ACL_FLOAT16, ACL_BF16, ACL_DT_UNDEFINED};
    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto self_desc = TensorDesc({32, 8, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
        auto scale_desc = TensorDesc({32, 1, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
        auto shift_desc = TensorDesc({32, 1, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
        auto out_desc = TensorDesc({32, 8, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
        auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        // if (ValidList[i] != ACL_DT_UNDEFINED) {
        //     EXPECT_EQ(aclRet, ACL_SUCCESS);
        //     ut.TestPrecision();
        // } else {
        //     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        // }
    }
}

// checkDtype different dtype of input
TEST_F(l2_modulate_test, ascend910B_case_3)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkDtype different dtype of input
TEST_F(l2_modulate_test, ascend910B_case_4)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for self
TEST_F(l2_modulate_test, ascend910B_case_5)
{
    auto self_desc = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for scale
TEST_F(l2_modulate_test, ascend910B_case_6)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    const auto reports = error_message::GetErrMgrRawErrorMessages();
    ExpectOptionalRankReports(reports, "The dimension of scaleOptional must be 2 or 3, but got 1.");
}

// checkShape for scale
TEST_F(l2_modulate_test, ascend910B_case_7)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for scale
TEST_F(l2_modulate_test, ascend910B_case_8)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for scale
TEST_F(l2_modulate_test, ascend910B_case_9)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for shift
TEST_F(l2_modulate_test, ascend910B_case_10)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    const auto reports = error_message::GetErrMgrRawErrorMessages();
    ExpectOptionalRankReports(reports, "The dimension of shiftOptional must be 2 or 3, but got 1.");
}

// checkShape for shift
TEST_F(l2_modulate_test, ascend910B_case_11)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for shift
TEST_F(l2_modulate_test, ascend910B_case_12)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for shift
TEST_F(l2_modulate_test, ascend910B_case_13)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// checkShape for out
TEST_F(l2_modulate_test, ascend910B_case_14)
{
    auto self_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({32, 8, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulate, INPUT(self_desc, scale_desc, shift_desc), OUTPUT(out_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
