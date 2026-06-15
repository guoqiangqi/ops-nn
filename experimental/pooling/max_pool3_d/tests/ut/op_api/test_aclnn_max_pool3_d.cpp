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

#include <vector>

#include "../../../op_api/aclnn_max_pool3_d.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;

namespace {
class L2MaxPool3DTest : public testing::Test {};

TEST_F(L2MaxPool3DTest, SuccessNdhwcFloat16)
{
    auto xDesc = TensorDesc({1, 4, 5, 6, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 2, 2, 3, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessNcdhwFloat32Ndc1hwc0Output)
{
    auto xDesc = TensorDesc({5, 11, 7, 3, 9}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({5, 7, 1, 3, 9, 32}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "SAME", padsDesc, dilationDesc, static_cast<int64_t>(0), "NCDHW"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessNdhwcFloat32Ndc1hwc0Output)
{
    auto xDesc = TensorDesc({5, 7, 3, 9, 11}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({5, 7, 1, 3, 9, 32}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "SAME", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessNcdhwFloat16Ndc1hwc0Output)
{
    auto xDesc = TensorDesc({7, 27, 25, 5, 13}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({7, 25, 2, 5, 13, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NCDHW"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessNdhwcFloat16Ndc1hwc0Output)
{
    auto xDesc = TensorDesc({5, 7, 3, 9, 11}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({5, 7, 1, 3, 9, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "SAME", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessNdhwcBf16Calculated)
{
    auto xDesc = TensorDesc({1, 3, 3, 3, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1.0, 1.0);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{1, 0, 1, 0, 1, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 2, 2, 2, 2}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "CALCULATED", padsDesc, dilationDesc, static_cast<int64_t>(1), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, SuccessEmptyTensor)
{
    auto xDesc = TensorDesc({1, 0, 5, 6, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 0, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(L2MaxPool3DTest, InvalidPadsLength)
{
    auto xDesc = TensorDesc({1, 4, 5, 6, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 2, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(
            xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MaxPool3DTest, InvalidDataFormat)
{
    auto xDesc = TensorDesc({1, 4, 5, 6, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 2, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(
            xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "INVALID"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MaxPool3DTest, InvalidOutputShape)
{
    auto xDesc = TensorDesc({1, 4, 5, 6, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 9, 9, 9, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MaxPool3DTest, InvalidNdc1hwc0ChannelCover)
{
    auto xDesc = TensorDesc({7, 27, 25, 5, 13}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1, 1});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({7, 25, 1, 5, 13, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NCDHW"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MaxPool3DTest, InvalidDtype)
{
    auto xDesc = TensorDesc({1, 4, 5, 6, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ksizeDesc = IntArrayDesc(std::vector<int64_t>{2, 3, 2});
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto padsDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto yDesc = TensorDesc({1, 2, 2, 3, 3}, ACL_DOUBLE, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaxPool3D,
        INPUT(xDesc, ksizeDesc, stridesDesc, "VALID", padsDesc, dilationDesc, static_cast<int64_t>(0), "NDHWC"),
        OUTPUT(yDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
} // namespace
