/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <array>
#include <memory>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_fused_adamw.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_fused_adamw_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_fused_adamw_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_fused_adamw_test TearDown" << std::endl; }
};

namespace {
using TensorListPtr = unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

TensorListPtr MakeTensorList(const vector<TensorDesc>& tensors)
{
    auto list = tensors.empty() ? aclCreateTensorList(nullptr, 0) : TensorListDesc(tensors).ToAclTypeRawPtr();
    return TensorListPtr(list, &aclDestroyTensorList);
}
} // namespace

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_nullptr)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(nullptr, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_grad_nullptr)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, nullptr, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_attr_error)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = -0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_diff_list_num)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params2 = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params, params2});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_error_dtype)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};

    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_step_error_dtype)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};

    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_diff_params_grad_dtype)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_diff_params_grad_shape)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[2], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(
        aclnnFusedAdamw,
        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList, gradScaleOptional,
              foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_empty_state_step)
{
    vector<int64_t> paramDims = {2, 2};
    auto params = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto emptyStep = TensorDesc(vector<int64_t>{0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({emptyStep});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, nullptr, 0.01f, 0.9f, 0.999f, 0.01f, 1e-8f, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_multi_element_state_step)
{
    vector<int64_t> paramDims = {2, 2};
    auto params = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(paramDims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto multiElementStep = TensorDesc(vector<int64_t>{2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 100);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({multiElementStep});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, nullptr, 0.01f, 0.9f, 0.999f, 0.01f, 1e-8f, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_empty_required_state)
{
    auto emptyState = TensorDesc(vector<int64_t>{0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto step = TensorDesc(vector<int64_t>{1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 100);
    auto paramsList = TensorListDesc({emptyState});
    auto gradsList = TensorListDesc({emptyState});
    auto expAvgsList = TensorListDesc({emptyState});
    auto expAvgSqsList = TensorListDesc({emptyState});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, nullptr, stateStepsList, nullptr,
                              nullptr, 0.01f, 0.9f, 0.999f, 0.01f, 1e-8f, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_max_state_shape_mismatch)
{
    auto params = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(vector<int64_t>{4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(vector<int64_t>{1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 100);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, nullptr, 0.01f, 0.9f, 0.999f, 0.01f, 1e-8f, true, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_empty_optional_max_state_list)
{
    auto params = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(vector<int64_t>{2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(vector<int64_t>{1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 100);
    auto paramsList = MakeTensorList({params});
    auto gradsList = MakeTensorList({grads});
    auto expAvgsList = MakeTensorList({expAvgs});
    auto expAvgSqsList = MakeTensorList({expAvgSqs});
    auto maxExpAvgSqsList = MakeTensorList({});
    auto stateStepsList = MakeTensorList({step});
    ASSERT_NE(maxExpAvgSqsList.get(), nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnFusedAdamwGetWorkspaceSize(paramsList.get(), gradsList.get(), expAvgsList.get(),
                                                  expAvgSqsList.get(), maxExpAvgSqsList.get(), stateStepsList.get(),
                                                  nullptr, nullptr, 0.01f, 0.9f, 0.999f, 0.01f, 1e-8f, false, false,
                                                  &workspaceSize, &executor);
    unique_ptr<aclOpExecutor> executorGuard(executor);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_success)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    // 前6个参数是 aclTensorList*，需要用 TensorListDesc 构造
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_max_exp_avg_sqs_mismatch_ignored_when_amsgrad_disabled)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {3, 3}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[2], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs2 = TensorDesc(selfDims[2], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs, maxExpAvgSqs2});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_fused_adamw_test, ascend910B2_fused_adamw_test_max_exp_avg_sqs_dtype_mismatch_ignored_when_amsgrad_disabled)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}, {8, 8}};
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto expAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto maxExpAvgSqs = TensorDesc(selfDims[0], ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto step = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 100.0);
    auto gradScaleOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 1.0);
    auto foundInfOptional = TensorDesc(selfDims[1], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.0, 0.0);
    auto lr = 0.01f;
    auto beta1 = 0.9f;
    auto beta2 = 0.999f;
    auto weightDecay = 0.01f;
    auto eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto expAvgsList = TensorListDesc({expAvgs});
    auto expAvgSqsList = TensorListDesc({expAvgSqs});
    auto maxExpAvgSqsList = TensorListDesc({maxExpAvgSqs});
    auto stateStepsList = TensorListDesc({step});
    auto ut = OP_API_UT(aclnnFusedAdamw,
                        INPUT(paramsList, gradsList, expAvgsList, expAvgSqsList, maxExpAvgSqsList, stateStepsList,
                              nullptr, foundInfOptional, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
