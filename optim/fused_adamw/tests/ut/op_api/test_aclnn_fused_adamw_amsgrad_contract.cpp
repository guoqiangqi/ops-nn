/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_fused_adamw.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"

namespace {

using TensorListPtr = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;
constexpr size_t PARAMS = 0;
constexpr size_t GRADS = 1;
constexpr size_t EXP_AVGS = 2;
constexpr size_t EXP_AVG_SQS = 3;
constexpr size_t MAX_EXP_AVG_SQS = 4;
constexpr size_t STATE_STEPS = 5;
constexpr std::array<size_t, 5> REQUIRED_LISTS = {PARAMS, GRADS, EXP_AVGS, EXP_AVG_SQS, STATE_STEPS};

TensorListPtr MakeList(const std::vector<TensorDesc>& tensors)
{
    // TensorListDesc asserts on an empty list, so construct that boundary through ACL.
    auto list = tensors.empty() ? aclCreateTensorList(nullptr, 0) : TensorListDesc(tensors).ToAclTypeRawPtr();
    return TensorListPtr(list, &aclDestroyTensorList);
}

class L2FusedAdamwAmsgradContractTest : public testing::Test {
protected:
    void SetUp() override { versionManager_ = std::make_unique<op::SocVersionManager>(op::SocVersion::ASCEND910B); }

    static std::vector<TensorListPtr> MakeInputs(aclDataType stepType = ACL_FLOAT)
    {
        std::vector<TensorListPtr> inputs;
        for (size_t i = 0; i <= STATE_STEPS; ++i) {
            inputs.emplace_back(
                MakeList({TensorDesc(i == STATE_STEPS ? std::vector<int64_t>{1} : std::vector<int64_t>{2, 2},
                                     i == STATE_STEPS ? stepType : ACL_FLOAT, ACL_FORMAT_ND)}));
        }
        return inputs;
    }

    static void ExpectStatus(const std::vector<TensorListPtr>& inputs, bool amsgrad, aclnnStatus expected)
    {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnFusedAdamwGetWorkspaceSize(inputs[PARAMS].get(), inputs[GRADS].get(), inputs[EXP_AVGS].get(),
                                                      inputs[EXP_AVG_SQS].get(), inputs[MAX_EXP_AVG_SQS].get(),
                                                      inputs[STATE_STEPS].get(), nullptr, nullptr, 0.01, 0.9, 0.999,
                                                      0.01, 1e-8, amsgrad, false, &workspaceSize, &executor);
        std::unique_ptr<aclOpExecutor> executorGuard(executor);
        EXPECT_EQ(status, expected);
    }

private:
    std::unique_ptr<op::SocVersionManager> versionManager_;
};

TEST_F(L2FusedAdamwAmsgradContractTest, valid_multielement_optimizer_states)
{
    for (bool amsgrad : {false, true}) {
        for (auto stepType : {ACL_FLOAT, ACL_INT64}) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(static_cast<int>(stepType));
            auto inputs = MakeInputs(stepType);
            ExpectStatus(inputs, amsgrad, ACLNN_SUCCESS);
        }
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, unused_max_state_may_be_absent)
{
    auto inputs = MakeInputs();
    inputs[MAX_EXP_AVG_SQS].reset();
    ExpectStatus(inputs, false, ACLNN_SUCCESS);
}

TEST_F(L2FusedAdamwAmsgradContractTest, unused_max_state_may_be_empty_list)
{
    auto inputs = MakeInputs();
    inputs[MAX_EXP_AVG_SQS] = MakeList({});
    ASSERT_NE(inputs[MAX_EXP_AVG_SQS].get(), nullptr);
    ExpectStatus(inputs, false, ACLNN_SUCCESS);
}

TEST_F(L2FusedAdamwAmsgradContractTest, enabled_amsgrad_requires_max_state)
{
    auto inputs = MakeInputs();
    inputs[MAX_EXP_AVG_SQS].reset();
    ExpectStatus(inputs, true, ACLNN_ERR_PARAM_INVALID);
    inputs[MAX_EXP_AVG_SQS] = MakeList({});
    ASSERT_NE(inputs[MAX_EXP_AVG_SQS].get(), nullptr);
    ExpectStatus(inputs, true, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2FusedAdamwAmsgradContractTest, required_lists_cannot_be_absent)
{
    for (bool amsgrad : {false, true}) {
        for (size_t index : REQUIRED_LISTS) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(index);
            auto inputs = MakeInputs();
            inputs[index].reset();
            ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_NULLPTR);
        }
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, required_lists_cannot_be_empty)
{
    for (bool amsgrad : {false, true}) {
        for (size_t index : REQUIRED_LISTS) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(index);
            auto inputs = MakeInputs();
            inputs[index] = MakeList({});
            ASSERT_NE(inputs[index].get(), nullptr);
            ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, required_list_lengths_must_match)
{
    for (bool amsgrad : {false, true}) {
        for (size_t index : REQUIRED_LISTS) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(index);
            auto inputs = MakeInputs();
            auto tensor = TensorDesc(index == STATE_STEPS ? std::vector<int64_t>{1} : std::vector<int64_t>{2, 2},
                                     ACL_FLOAT, ACL_FORMAT_ND);
            inputs[index] = MakeList({tensor, tensor});
            ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, required_tensor_elements_cannot_be_empty)
{
    for (bool amsgrad : {false, true}) {
        for (size_t index : REQUIRED_LISTS) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(index);
            auto inputs = MakeInputs();
            inputs[index] = MakeList({TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND)});
            ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, enabled_max_state_shape_must_match)
{
    auto inputs = MakeInputs();
    inputs[MAX_EXP_AVG_SQS] = MakeList({TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)});
    ExpectStatus(inputs, true, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2FusedAdamwAmsgradContractTest, matching_empty_data_tensors_are_not_valid_states)
{
    for (bool amsgrad : {false, true}) {
        auto inputs = MakeInputs();
        for (size_t index = PARAMS; index < STATE_STEPS; ++index) {
            inputs[index] = MakeList({TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND)});
        }
        ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, enabled_max_state_list_length_must_match)
{
    auto inputs = MakeInputs();
    auto tensor = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    inputs[MAX_EXP_AVG_SQS] = MakeList({tensor, tensor});
    ExpectStatus(inputs, true, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2FusedAdamwAmsgradContractTest, valid_two_parameter_lists)
{
    for (bool amsgrad : {false, true}) {
        auto inputs = MakeInputs();
        for (size_t index = PARAMS; index < STATE_STEPS; ++index) {
            inputs[index] = MakeList(
                {TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)});
        }
        inputs[STATE_STEPS] = MakeList(
            {TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)});
        ExpectStatus(inputs, amsgrad, ACLNN_SUCCESS);
    }
}

TEST_F(L2FusedAdamwAmsgradContractTest, state_steps_reject_multiple_elements)
{
    for (bool amsgrad : {false, true}) {
        for (auto stepType : {ACL_FLOAT, ACL_INT64}) {
            SCOPED_TRACE(amsgrad);
            SCOPED_TRACE(static_cast<int>(stepType));
            auto inputs = MakeInputs(stepType);
            inputs[STATE_STEPS] = MakeList({TensorDesc({2}, stepType, ACL_FORMAT_ND)});
            ExpectStatus(inputs, amsgrad, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

} // namespace
