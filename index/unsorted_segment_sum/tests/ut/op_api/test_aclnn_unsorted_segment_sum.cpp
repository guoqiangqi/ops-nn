/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_unsorted_segment_sum.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_unsorted_segment_sum_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "unsorted_segment_sum_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "unsorted_segment_sum_test TearDown" << endl; }
};

// 正常场景: float32 x + int32 segmentIds + int64 numSegments
TEST_F(l2_unsorted_segment_sum_test, case_001_float32_int32_normal)
{
    auto xTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto numSegments = ScalarDesc(static_cast<int64_t>(4));
    auto outTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 正常场景: int64 x + 多维 int64 segmentIds
TEST_F(l2_unsorted_segment_sum_test, case_002_int64_multidim_ids_normal)
{
    auto xTensor = TensorDesc({2, 3, 5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto numSegments = ScalarDesc(static_cast<int64_t>(4));
    auto outTensor = TensorDesc({4, 5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 异常场景: segmentIds dtype 不支持(float)
TEST_F(l2_unsorted_segment_sum_test, case_003_segment_ids_dtype_invalid)
{
    auto xTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    auto numSegments = ScalarDesc(static_cast<int64_t>(4));
    auto outTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 异常场景: numSegments 小于等于 0
TEST_F(l2_unsorted_segment_sum_test, case_004_num_segments_not_positive)
{
    auto xTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto numSegments = ScalarDesc(static_cast<int64_t>(0));
    auto outTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 异常场景: out 与 x dtype 不一致
TEST_F(l2_unsorted_segment_sum_test, case_005_out_dtype_not_match)
{
    auto xTensor = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto numSegments = ScalarDesc(static_cast<int64_t>(4));
    auto outTensor = TensorDesc({4, 3}, ACL_INT32, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 异常场景: x 的维度个数小于 segmentIds 的维度个数
TEST_F(l2_unsorted_segment_sum_test, case_006_x_rank_less_than_ids_rank)
{
    auto xTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto idsTensor = TensorDesc({1, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto numSegments = ScalarDesc(static_cast<int64_t>(4));
    auto outTensor = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xTensor, idsTensor, numSegments), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
