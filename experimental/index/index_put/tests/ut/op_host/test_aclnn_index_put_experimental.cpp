/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_api/aclnn_index_put_experimental.h"

#include <gtest/gtest.h>
#include <vector>

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

namespace {

class TestAclnnIndexPutExperimental : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "aclnn_index_put_experimental_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "aclnn_index_put_experimental_test TearDown" << std::endl; }
};

} // namespace

TEST_F(TestAclnnIndexPutExperimental, values_shape_not_broadcastable)
{
    auto selfDesc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indexDesc = TensorDesc({}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto valuesDesc = TensorDesc({5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);

    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnIndexPutExperimental, INPUT(selfDesc, indicesDesc, valuesDesc, false, false), OUTPUT());
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndexPutExperimental, empty_index_is_noop)
{
    auto selfDesc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto emptyIndexDesc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto scalarIndexDesc = TensorDesc({}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto indicesDesc = TensorListDesc({emptyIndexDesc, scalarIndexDesc});
    auto valuesDesc = TensorDesc({5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);

    uint64_t workspaceSize = 1;
    auto ut = OP_API_UT(aclnnIndexPutExperimental, INPUT(selfDesc, indicesDesc, valuesDesc, false, false), OUTPUT());
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0);
}

TEST_F(TestAclnnIndexPutExperimental, none_index_uses_nullptr)
{
    auto selfTensor = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto scalarIndex = TensorDesc({}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto valuesTensor = TensorDesc({3}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();

    const aclTensor* indexArray[] = {nullptr, scalarIndex.get()};
    auto indices = aclCreateTensorList(indexArray, 2);
    ASSERT_NE(indices, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnIndexPutExperimentalGetWorkspaceSize(selfTensor.get(), indices, valuesTensor.get(), false, false,
                                                         &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
    if (executor != nullptr) {
        delete executor;
    }
    scalarIndex.release();
    EXPECT_EQ(aclDestroyTensorList(indices), ACLNN_SUCCESS);
}
