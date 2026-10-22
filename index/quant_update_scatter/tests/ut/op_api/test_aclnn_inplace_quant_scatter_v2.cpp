/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include <limits>
#include "opdev/platform.h"
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_quant_scatter_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_inplace_quant_scatter_test_v2 : public testing::Test {
protected:
    op::SocVersionManager platform_{op::SocVersion::ASCEND950};
    static void SetUpTestCase() { cout << "l2_inplace_quant_scatter_test_v2 SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_inplace_quant_scatter_test_v2 TearDown" << endl; }
};

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_dtype_combine_err1)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // precision simulate
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_dtype_combine_err2)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = nullptr;
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // precision simulate
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_self_dtype_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT64, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_indices_dtype_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT8, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_updates_dtype_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_quantScales_dtype_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_quantZeroPoints_dtype_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_INT64, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_round_mode_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "round";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_hi8_round_mode_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({24, 4096, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_abnormal_shape_invalid)
{
    // 使用**Desc描述host api输入输出
    auto selfRefDesc = TensorDesc({2, 12, 4096, 128}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({24}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({24, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto quantZeroPointsDesc = TensorDesc({1, 1, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reduction = 1;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                        INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, quantZeroPointsDesc, axis,
                              quantAxis, reduction, roundMode),
                        OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_unsupported_reduction_compatible)
{
    auto selfRefDesc = TensorDesc({2, 3, 16, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<std::array<int64_t, 3>> cases = {
        {-2, -1, -1}, {-2, -1, 0}, {-2, -1, 2}, {-2, -1, std::numeric_limits<int64_t>::max()}};
    for (const auto& attrs : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << attrs[0] << ", quantAxis=" << attrs[1]
                                        << ", reduction=" << attrs[2]);
        auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                            INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, nullptr, attrs[0], attrs[1],
                                  attrs[2], "rint"),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_unsupported_axis_compatible)
{
    auto selfRefDesc = TensorDesc({2, 3, 16, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<std::array<int64_t, 3>> cases = {{-5, -1, 1},
                                                       {-4, -1, 1},
                                                       {-1, -1, 1},
                                                       {0, -1, 1},
                                                       {3, -1, 1},
                                                       {4, -1, 1},
                                                       {std::numeric_limits<int64_t>::min(), -1, 1},
                                                       {std::numeric_limits<int64_t>::max(), -1, 1}};
    for (const auto& attrs : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << attrs[0] << ", quantAxis=" << attrs[1]
                                        << ", reduction=" << attrs[2]);
        auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                            INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, nullptr, attrs[0], attrs[1],
                                  attrs[2], "rint"),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_unsupported_quant_axis_compatible)
{
    auto selfRefDesc = TensorDesc({2, 3, 16, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<std::array<int64_t, 3>> cases = {{-2, -5, 1},
                                                       {-2, -2, 1},
                                                       {-2, 0, 1},
                                                       {-2, 2, 1},
                                                       {-2, 4, 1},
                                                       {-2, std::numeric_limits<int64_t>::min(), 1},
                                                       {-2, std::numeric_limits<int64_t>::max(), 1}};
    for (const auto& attrs : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << attrs[0] << ", quantAxis=" << attrs[1]
                                        << ", reduction=" << attrs[2]);
        auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                            INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, nullptr, attrs[0], attrs[1],
                                  attrs[2], "rint"),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_valid_attributes)
{
    auto selfRefDesc = TensorDesc({2, 3, 16, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3, 16, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<std::array<int64_t, 3>> cases = {{-3, -1, 1}, {-2, -1, 1}, {1, -1, 1}, {2, -1, 1},
                                                       {-3, 3, 1},  {-2, 3, 1},  {1, 3, 1},  {2, 3, 1}};
    for (const auto& attrs : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << attrs[0] << ", quantAxis=" << attrs[1]
                                        << ", reduction=" << attrs[2]);
        auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                            INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, nullptr, attrs[0], attrs[1],
                                  attrs[2], "rint"),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_inplace_quant_scatter_test_v2, ascend950_test_empty_unsupported_attributes_compatible)
{
    auto selfRefDesc = TensorDesc({2, 3, 16, 0}, ACL_INT8, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto quantScalesDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<std::array<int64_t, 3>> cases = {{-2, -1, 0}, {0, -1, 1}, {-2, 0, 1}};
    for (const auto& attrs : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << attrs[0] << ", quantAxis=" << attrs[1]
                                        << ", reduction=" << attrs[2]);
        auto ut = OP_API_UT(aclnnInplaceQuantScatterV2,
                            INPUT(selfRefDesc, indicesDesc, updatesDesc, quantScalesDesc, nullptr, attrs[0], attrs[1],
                                  attrs[2], "rint"),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}
