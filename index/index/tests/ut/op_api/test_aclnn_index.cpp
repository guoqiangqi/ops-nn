/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_api/aclnn_index.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

class l2_index_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_index_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_index_test TearDown" << std::endl; }
};

class l2_index_empty_indices_test : public testing::TestWithParam<op::SocVersion> {
protected:
    void SetUp() override { socVersionManager_ = make_unique<op::SocVersionManager>(GetParam()); }

    unique_ptr<op::SocVersionManager> socVersionManager_;
};

TEST_F(l2_index_test, l2_test_success_fp32)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_P(l2_index_empty_indices_test, l2_test_self_empty_fp32)
{
    vector<int64_t> self_shape = {0, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_out_empty_fp32)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 0}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_P(l2_index_empty_indices_test, l2_test_all_indices_empty_non_empty_out_fp32)
{
    vector<int64_t> self_shape = {3, 4};
    vector<int64_t> indices_shape = {0};
    vector<int64_t> out_shape = {3, 4};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    for (size_t indices_count = 1; indices_count <= 2; ++indices_count) {
        SCOPED_TRACE(indices_count);
        auto tensor_list_desc = TensorListDesc(vector<TensorDesc>(indices_count, indices_desc));
        auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), OUTPUT(out_desc));

        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_index_empty_indices_test, l2_test_all_indices_empty_empty_out_fp32)
{
    vector<int64_t> self_shape = {3, 4};
    vector<int64_t> indices_shape = {0};
    vector<int64_t> out_shape = {0, 4};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    for (size_t indices_count = 1; indices_count <= 2; ++indices_count) {
        SCOPED_TRACE(indices_count);
        auto tensor_list_desc = TensorListDesc(vector<TensorDesc>(indices_count, indices_desc));
        auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), OUTPUT(out_desc));

        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST_P(l2_index_empty_indices_test, l2_test_empty_indices_list_fp32)
{
    unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> indices(aclCreateTensorList(nullptr, 0),
                                                                       aclDestroyTensorList);
    ASSERT_TRUE(indices != nullptr);

    struct TestCase {
        vector<int64_t> self_shape;
        vector<int64_t> out_shape;
        aclnnStatus expected;
    };
    const vector<TestCase> cases = {{{3, 4}, {3, 4}, ACLNN_ERR_PARAM_INVALID},
                                    {{3, 4}, {0, 4}, ACLNN_SUCCESS},
                                    {{0, 4}, {3, 4}, ACLNN_SUCCESS},
                                    {{0, 4}, {0, 4}, ACLNN_SUCCESS}};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(::testing::Message()
                     << "self dim 0: " << test_case.self_shape[0] << ", out dim 0: " << test_case.out_shape[0]);
        auto self = TensorDesc(test_case.self_shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto out = TensorDesc(test_case.out_shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        uint64_t workspaceSize = 1;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnIndexGetWorkspaceSize(self.get(), indices.get(), out.get(), &workspaceSize, &executor);
        unique_ptr<aclOpExecutor> executorGuard(executor);
        EXPECT_EQ(ret, test_case.expected);
        if (test_case.expected == ACLNN_SUCCESS) {
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

TEST_P(l2_index_empty_indices_test, l2_test_all_indices_empty_self_empty_fp32)
{
    auto self_desc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indices_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    for (const auto& out_shape : {vector<int64_t>{3, 4}, vector<int64_t>{0, 4}}) {
        for (size_t indices_count = 1; indices_count <= 2; ++indices_count) {
            SCOPED_TRACE(::testing::Message() << "indices count: " << indices_count << ", out dim 0: " << out_shape[0]);
            auto tensor_list_desc = TensorListDesc(vector<TensorDesc>(indices_count, indices_desc));
            auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), OUTPUT(out_desc));

            uint64_t workspaceSize = 1;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(EmptyIndicesPlatforms, l2_index_empty_indices_test,
                         testing::Values(op::SocVersion::ASCEND310P, op::SocVersion::ASCEND910_93,
                                         op::SocVersion::ASCEND950));

TEST_F(l2_index_test, l2_test_success_multi_indices_aicore)
{
    vector<int64_t> self_shape = {30, 30};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({indices_desc, indices_desc});
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_multi_indices_aicpu)
{
    vector<int64_t> self_shape = {30, 30};
    vector<int64_t> indices_shape = {500001};
    vector<int64_t> out_shape = {{500001}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({indices_desc, indices_desc});
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_fp16)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_int64)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_int32)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_int8)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_bool)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_success_uint8)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_UINT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_failed_nullptr)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(nullptr, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_test, l2_test_failed_unmatch_dtype)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_test, l2_test_success_single_indices_int_aicore)
{
    vector<int64_t> self_shape = {600000, 80};
    vector<int64_t> indices_shape = {5000};
    vector<int64_t> out_shape = {{5000, 80}};

    auto self_desc = TensorDesc(self_shape, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, ascend910B2_l2_test_success_bf16_aicore)
{
    vector<int64_t> self_shape = {600000, 80};
    vector<int64_t> indices_shape = {5000};
    vector<int64_t> out_shape = {{5000, 80}};

    auto self_desc = TensorDesc(self_shape, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, ascend910B2_l2_test_partial_continous)
{
    vector<int64_t> self_shape = {120, 196, 7};
    vector<int64_t> indices_shape = {9000};
    vector<int64_t> out_shape = {{9000, 7}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({indices_desc, indices_desc});
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, ascend910B2_l2_test_non_first_axis)
{
    vector<int64_t> self_shape = {120, 197, 4096};
    vector<int64_t> indices_shape = {1};
    vector<int64_t> empty_shape = {0};
    vector<int64_t> out_shape = {{120, 1, 4096}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto empty_indices_desc = TensorDesc(empty_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({empty_indices_desc, indices_desc});
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, ascend910B2_l2_test_non_first_axis_small_tail)
{
    vector<int64_t> self_shape = {512, 26, 16};
    vector<int64_t> indices_shape = {2496};
    vector<int64_t> empty_shape = {0};
    vector<int64_t> out_shape = {{512, 2496}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto empty_indices_desc = TensorDesc(empty_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({empty_indices_desc, indices_desc, indices_desc});
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_test, l2_test_failed_unsupport_format)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_FRACTAL_NZ).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_test, ascend950_l2_test_success_fp32)
{
    vector<int64_t> self_shape = {30, 10};
    vector<int64_t> indices_shape = {5};
    vector<int64_t> out_shape = {{5, 10}};

    auto self_desc = TensorDesc(self_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indices_desc = TensorDesc(indices_shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 25);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(self_desc, tensor_list_desc), // host api输入
                        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
