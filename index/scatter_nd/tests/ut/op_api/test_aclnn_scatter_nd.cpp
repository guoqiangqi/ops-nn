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
#include "gtest/gtest.h"
#include "opdev/op_log.h"
#include "../../../op_api/aclnn_scatter_nd.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_scatter_nd_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterNd Test Setup" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterNd Test TearDown" << std::endl;
    }
};

// normal case: float32, indices INT32
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_001_normal_float32_int32)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: float16, indices INT32
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_002_normal_float16_int32)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 8);
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(9, 12);
    auto outDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: float32, indices INT64
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_003_normal_float32_int64)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: bfloat16
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_004_normal_bfloat16)
{
    auto dataDesc = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 8);
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(9, 12);
    auto outDesc = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: multi-dimension
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_005_normal_multi_dimension)
{
    auto dataDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 16);
    auto indicesDesc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 2});
    auto updatesDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0});
    auto outDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: 3D tensor
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_006_normal_3d_tensor)
{
    auto dataDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 24);
    auto indicesDesc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 1});
    auto updatesDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(25, 48);
    auto outDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// empty tensor
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_007_normal_empty_tensor)
{
    auto dataDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({0, 1}, ACL_INT32, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// CheckNotNull: null data
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_008_exception_null_data)
{
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT((aclTensor*)nullptr, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull: null indices
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_009_exception_null_indices)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, (aclTensor*)nullptr, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull: null updates
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_010_exception_null_updates)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, (aclTensor*)nullptr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull: null out
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_011_exception_null_out)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT((aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid: unsupported dtype (double)
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_012_exception_double_dtype_not_supported)
{
    auto dataDesc = TensorDesc({8}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({8}, ACL_DOUBLE, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid: indices unsupported dtype (float)
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_013_exception_indices_dtype_not_supported)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{4.0, 3.0, 1.0, 7.0});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckShape: data and out shape mismatch
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_014_exception_shape_mismatch)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckShape: updates shape mismatch
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_015_exception_updates_shape_mismatch)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0, 13.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// normal case: non-contiguous tensor
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_016_normal_non_contiguous)
{
    auto dataDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(1, 8);
    auto indicesDesc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 1});
    auto updatesDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(9, 16);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// normal case: different formats
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_017_normal_different_format)
{
    vector<aclFormat> ValidList = {
        ACL_FORMAT_ND,
        ACL_FORMAT_NC1HWC0,
        ACL_FORMAT_FRACTAL_NZ,
    };

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto dataDesc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ValidList[i]).ValueRange(1, 16);
        auto indicesDesc = TensorDesc({1, 1}, ACL_INT32, ValidList[i]).Value(vector<int32_t>{0});
        auto updatesDesc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ValidList[i]).ValueRange(17, 32);
        auto outDesc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ValidList[i]).Precision(0.0001, 0.0001);
        
        auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);

        EXPECT_EQ(aclRet, ACL_SUCCESS);
    }
}

// Ascend950 specific test
TEST_F(l2_scatter_nd_test, Ascend950_scatter_nd_testcase_001_normal_float32)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{9.0, 10.0, 11.0, 12.0});
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// large dimension test (max 8D)
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_018_normal_large_dimension)
{
    auto dataDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 256);
    auto indicesDesc = TensorDesc({1, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 0});
    auto updatesDesc = TensorDesc({1, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(257, 512);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// boundary case: indices last dimension equals data rank
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_019_normal_indices_last_dim_equal_rank)
{
    auto dataDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 16);
    auto indicesDesc = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 0, 1, 1});
    auto updatesDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{17.0, 18.0});
    auto outDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dtype mismatch between data and updates - should fail
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_020_exception_dtype_mismatch)
{
    auto dataDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(9, 12);
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// complex dtype not supported
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_021_exception_complex64_dtype_not_supported)
{
    auto dataDesc = TensorDesc({8}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({8}, ACL_COMPLEX64, ACL_FORMAT_ND);
    
    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// bool dtype
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_022_normal_bool_dtype)
{
    auto dataDesc = TensorDesc({8}, ACL_BOOL, ACL_FORMAT_ND).Value(vector<bool>{true, false, true, false, true, false, true, false});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_BOOL, ACL_FORMAT_ND).Value(vector<bool>{false, true, false, true});
    auto outDesc = TensorDesc({8}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// int32 dtype for updates - not supported based on op_def
TEST_F(l2_scatter_nd_test, scatter_nd_testcase_023_exception_int32_dtype)
{
    auto dataDesc = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8});
    auto indicesDesc = TensorDesc({4, 1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 3, 1, 7});
    auto updatesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{9, 10, 11, 12});
    auto outDesc = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnScatterNd, INPUT(dataDesc, indicesDesc, updatesDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}