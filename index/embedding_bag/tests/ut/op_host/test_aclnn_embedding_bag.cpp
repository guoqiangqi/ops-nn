/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_embedding_bag.cpp
 * \brief
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "../../../op_api/aclnn_embedding_bag.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

namespace error_code_ut {
void FailNextAiCoreLauncher();
}

using namespace std;
using namespace op;

class l2_embedding_bag_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "embedding_bag_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "embedding_bag_test TearDown" << endl; }
};

TEST_F(l2_embedding_bag_test, case_0)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, case_1)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 2;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, case_2)
{
    auto tensorWeightDesc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 0, 1});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 2});
    bool scaleGradByFreq = false;
    int64_t mode = 0;
    bool sparse = false;
    auto tensorperSampleWeightsDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              tensorperSampleWeightsDesc, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, null_weight_reports_one_formal_error)
{
    auto tensorWeightDesc = nullptr;
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
    const auto rawErrors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::vector<ErrorManager::ErrorItem> errors;
    for (const auto& error : rawErrors) {
        // Host UT has no device context; Runtime diagnostics are a separate failure domain.
        if (error.error_id != "EE1018" && error.error_id != "EE1001") {
            errors.push_back(error);
        }
    }
    std::string diagnostics;
    for (const auto& error : errors) {
        diagnostics += error.error_id + ": " + error.error_message + "\n";
    }
    ASSERT_EQ(errors.size(), 1U) << diagnostics;
    EXPECT_EQ(errors[0].error_id, "EZ0004");
    EXPECT_NE(errors[0].error_message.find("weight"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find("aclnnEmbeddingBag"), std::string::npos);
}

TEST_F(l2_embedding_bag_test, invalid_weight_rank_reports_one_formal_error)
{
    auto tensorWeightDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    const auto rawErrors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::vector<ErrorManager::ErrorItem> errors;
    for (const auto& error : rawErrors) {
        // Host UT has no device context; Runtime diagnostics are a separate failure domain.
        if (error.error_id != "EE1018" && error.error_id != "EE1001") {
            errors.push_back(error);
        }
    }
    std::string diagnostics;
    for (const auto& error : errors) {
        diagnostics += error.error_id + ": " + error.error_message + "\n";
    }
    ASSERT_EQ(errors.size(), 1U) << diagnostics;
    EXPECT_EQ(errors[0].error_id, "EZ0012");
    EXPECT_NE(errors[0].error_message.find("weight"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find("aclnnEmbeddingBag"), std::string::npos);
}

TEST_F(l2_embedding_bag_test, invalid_weight_dtype_reports_one_formal_error)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    const auto rawErrors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::vector<ErrorManager::ErrorItem> errors;
    for (const auto& error : rawErrors) {
        // Host UT has no device context; Runtime diagnostics are a separate failure domain.
        if (error.error_id != "EE1018" && error.error_id != "EE1001") {
            errors.push_back(error);
        }
    }
    std::string diagnostics;
    for (const auto& error : errors) {
        diagnostics += error.error_id + ": " + error.error_message + "\n";
    }
    ASSERT_EQ(errors.size(), 1U) << diagnostics;
    EXPECT_EQ(errors[0].error_id, "EZ0020");
    EXPECT_NE(errors[0].error_message.find("weight"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find("aclnnEmbeddingBag"), std::string::npos);
}

TEST_F(l2_embedding_bag_test, launcher_failure_preserves_first_error)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    error_code_ut::FailNextAiCoreLauncher();
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER_NULLPTR);
    const auto rawErrors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::vector<ErrorManager::ErrorItem> errors;
    for (const auto& error : rawErrors) {
        // Host UT has no device context; Runtime diagnostics are a separate failure domain.
        if (error.error_id != "EE1018" && error.error_id != "EE1001") {
            errors.push_back(error);
        }
    }
    std::string diagnostics;
    for (const auto& error : errors) {
        diagnostics += error.error_id + ": " + error.error_message + "\n";
    }
    ASSERT_EQ(errors.size(), 1U) << diagnostics;
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_NE(errors[0].error_message.find("injected launcher failure"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find("EmbeddingBag"), std::string::npos);
}
