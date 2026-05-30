/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <array>
#include <vector>

#include "aclnn_crypto.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_crypto_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "crypto_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "crypto_test TearDown" << endl;
    }

    TensorDesc GetKeyTensorDesc() const
    {
        return TensorDesc({16}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0.0, 255.0);
    }

    TensorDesc GetInputTensorDesc() const
    {
        return TensorDesc({32}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0.0, 255.0);
    }

    TensorDesc GetOutputTensorDesc() const
    {
        return TensorDesc({32}, ACL_UINT8, ACL_FORMAT_ND);
    }

    TensorDesc GetIvTensorDesc() const
    {
        return TensorDesc({12}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0.0, 255.0);
    }

    ScalarDesc GetOpConfig() const
    {
        return ScalarDesc(ACL_UINT32, 1);
    }

    TensorDesc GetTagTensorDesc() const
    {
        return TensorDesc({16}, ACL_UINT8, ACL_FORMAT_ND);
    }

    TensorDesc GetAadTensorDesc() const
    {
        return TensorDesc({16}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0.0, 255.0);
    }

    TensorDesc GetYTensorDesc() const
    {
        return TensorDesc({1}, ACL_UINT32, ACL_FORMAT_ND);
    }
};

TEST_F(l2_crypto_test, case_success)
{
    auto ut = OP_API_UT(aclnnCryptoGetWorkspaceSize,
                        INPUT(GetKeyTensorDesc(), GetInputTensorDesc(), GetOutputTensorDesc(), GetIvTensorDesc(),
                              GetOpConfig(), GetTagTensorDesc(), GetAadTensorDesc()),
                        OUTPUT(GetYTensorDesc()));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_crypto_test, case_nullptr_key)
{
    auto ut = OP_API_UT(aclnnCryptoGetWorkspaceSize,
                        INPUT((aclTensor *)nullptr, GetInputTensorDesc(), GetOutputTensorDesc(), GetIvTensorDesc(),
                              GetOpConfig(), GetTagTensorDesc(), GetAadTensorDesc()),
                        OUTPUT(GetYTensorDesc()));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_crypto_test, case_nullptr_input)
{
    auto ut = OP_API_UT(aclnnCryptoGetWorkspaceSize,
                        INPUT(GetKeyTensorDesc(), (aclTensor *)nullptr, GetOutputTensorDesc(), GetIvTensorDesc(),
                              GetOpConfig(), GetTagTensorDesc(), GetAadTensorDesc()),
                        OUTPUT(GetYTensorDesc()));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_crypto_test, case_nullptr_y)
{
    auto ut = OP_API_UT(aclnnCryptoGetWorkspaceSize,
                        INPUT(GetKeyTensorDesc(), GetInputTensorDesc(), GetOutputTensorDesc(), GetIvTensorDesc(),
                              GetOpConfig(), GetTagTensorDesc(), GetAadTensorDesc()),
                        OUTPUT((aclTensor *)nullptr));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}
