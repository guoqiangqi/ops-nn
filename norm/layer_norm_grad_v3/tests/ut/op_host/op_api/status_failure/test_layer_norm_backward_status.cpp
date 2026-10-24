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
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/fill.h"
#include "level0/squeeze.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "../../../../../op_host/op_api/aclnn_layer_norm_backward.h"
#include "../../../../../op_host/op_api/layer_norm_beta_gamma_backprop_v2.h"
#include "../../../../../op_host/op_api/layer_norm_grad_v3.h"
#include "../../../../../op_host/op_api/layer_norm_x_backprop_v3.h"
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"

namespace {
constexpr size_t OUTPUT_COUNT = 3;
constexpr uint64_t WORKSPACE_SENTINEL = 123456;
enum class Failure { NONE, TEMP_RESULT, CAST, VIEW_COPY };

// 仅链接到本测试目标的 L0 桩；入口与 GenOutWithMask 均来自实际产品源码。
struct FaultState {
    Failure failure = Failure::NONE;
    size_t failedOutput = 0;
    std::array<const aclTensor*, OUTPUT_COUNT> results{};
    std::array<const aclTensor*, OUTPUT_COUNT> outputs{};
    std::array<const aclTensor*, 2> reducedResults{};
    const aclTensor* weight = nullptr;
    std::array<size_t, OUTPUT_COUNT> castCalls{};
    std::array<size_t, OUTPUT_COUNT> copyCalls{};
    size_t failureHits = 0;
    size_t fusedCalls = 0;
    size_t splitCalls = 0;
};

FaultState fault;

aclTensor* MakeResult(size_t output, const aclTensor* shapeSource, op::DataType dtype, aclOpExecutor* executor)
{
    auto result = executor->AllocTensor(shapeSource->GetViewShape(), dtype, op::Format::FORMAT_ND);
    EXPECT_NE(result, nullptr);
    fault.results[output] = result;
    if (fault.failure == Failure::TEMP_RESULT && fault.failedOutput == output) {
        ++fault.failureHits;
        return nullptr;
    }
    return result;
}
} // namespace

namespace l0op {
const aclTensor* Contiguous(const aclTensor* input, aclOpExecutor*) { return input; }

const aclTensor* Cast(const aclTensor* input, op::DataType dtype, aclOpExecutor* executor)
{
    for (size_t output = 0; output < OUTPUT_COUNT; ++output) {
        if (input == fault.results[output]) {
            ++fault.castCalls[output];
            if (fault.failure == Failure::CAST && fault.failedOutput == output) {
                ++fault.failureHits;
                return nullptr;
            }
        }
    }
    return executor->AllocTensor(input->GetViewShape(), dtype, op::Format::FORMAT_ND);
}

const aclTensor* ViewCopy(const aclTensor*, const aclTensor* output, aclOpExecutor*)
{
    for (size_t index = 0; index < OUTPUT_COUNT; ++index) {
        if (output == fault.outputs[index]) {
            ++fault.copyCalls[index];
            if (fault.failure == Failure::VIEW_COPY && fault.failedOutput == index) {
                ++fault.failureHits;
                return nullptr;
            }
        }
    }
    return output;
}

const aclTensor* Fill(const aclTensor*, const aclTensor*, const aclIntArray*, aclOpExecutor*)
{
    ADD_FAILURE() << "本组用例提供 weight，不应进入 Fill";
    return nullptr;
}

const std::array<aclTensor*, GRAD_V3_OUT_NUM> LayerNormGradV3(const aclTensor*, const aclTensor* input,
                                                              const aclTensor*, const aclTensor*,
                                                              const aclTensor* weight, const aclBoolArray*,
                                                              const op::DataType gradWeightType,
                                                              aclOpExecutor* executor)
{
    ++fault.fusedCalls;
    auto dx = MakeResult(0, input, input->GetDataType(), executor);
    auto dw = MakeResult(1, weight, gradWeightType, executor);
    auto db = MakeResult(2, weight, gradWeightType, executor);
    return {dx, dw, db};
}

const std::array<aclTensor*, X_V3_OUT_NUM> LayerNormXBackpropV3(const aclTensor*, const aclTensor* input,
                                                                const aclTensor*, const aclTensor*,
                                                                const aclTensor* weight, aclOpExecutor* executor)
{
    ++fault.splitCalls;
    fault.weight = weight;
    auto dx = MakeResult(0, input, input->GetDataType(), executor);
    auto intermediate = executor->AllocTensor(input->GetViewShape(), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    EXPECT_NE(intermediate, nullptr);
    return {dx, intermediate};
}

const std::array<aclTensor*, 2> LayerNormBetaGammaBackpropV2(const aclTensor*, const aclTensor*, const aclIntArray*,
                                                             aclOpExecutor* executor)
{
    auto dw = executor->AllocTensor(fault.weight->GetViewShape(), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto db = executor->AllocTensor(fault.weight->GetViewShape(), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    EXPECT_NE(dw, nullptr);
    EXPECT_NE(db, nullptr);
    fault.reducedResults = {dw, db};
    return {dw, db};
}

const aclTensor* SqueezeNd(const aclTensor* input, const aclIntArray*, aclOpExecutor* executor)
{
    const size_t output = input == fault.reducedResults[0] ? 1 : 2;
    EXPECT_EQ(input, fault.reducedResults[output - 1]);
    // 参数梯度在 SqueezeNd 之后才进入 helper；在这里注入空结果，避免被此前已有的检查截住。
    return MakeResult(output, fault.weight, input->GetDataType(), executor);
}
} // namespace l0op

namespace op {
aclnnStatus ProcessEmptyTensorWithValue(aclTensor*, float, aclOpExecutor*)
{
    ADD_FAILURE() << "本组只覆盖非空输入，不应进入空 Tensor 处理";
    return ACLNN_ERR_INNER_NULLPTR;
}
} // namespace op

namespace {
class LayerNormBackwardStatusTest : public testing::Test {
protected:
    void SetUp() override { fault = FaultState{}; }

    aclnnStatus Run(bool fused, const std::vector<bool>& mask)
    {
        op::NpuArchManager arch(fused ? NpuArch::DAV_2201 : NpuArch::DAV_1001);
        auto gradOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto input = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto mean = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto rstd = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto weight = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto bias = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto dx = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto dw = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto db = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto normalizedShape = IntArrayDesc(std::vector<int64_t>{4}).ToAclType();
        auto outputMask = BoolArrayDesc(mask).ToAclType();
        fault.outputs = {mask[0] ? dx.get() : nullptr, mask[1] ? dw.get() : nullptr, mask[2] ? db.get() : nullptr};

        uint64_t workspace = WORKSPACE_SENTINEL;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnLayerNormBackwardGetWorkspaceSize(
            gradOut.get(), input.get(), normalizedShape.get(), mean.get(), rstd.get(), weight.get(), bias.get(),
            outputMask.get(), const_cast<aclTensor*>(fault.outputs[0]), const_cast<aclTensor*>(fault.outputs[1]),
            const_cast<aclTensor*>(fault.outputs[2]), &workspace, &executor);
        if (status == ACLNN_SUCCESS) {
            EXPECT_NE(executor, nullptr);
            EXPECT_NE(workspace, WORKSPACE_SENTINEL);
        } else {
            EXPECT_EQ(executor, nullptr);
            EXPECT_EQ(workspace, WORKSPACE_SENTINEL);
        }
        delete executor;
        return status;
    }

    void ExpectBranch(bool fused)
    {
        EXPECT_EQ(fault.fusedCalls, fused ? 1U : 0U);
        EXPECT_EQ(fault.splitCalls, fused ? 0U : 1U);
    }
};

using FailureCase = std::tuple<bool, size_t, Failure>;
class LayerNormBackwardFailureTest : public LayerNormBackwardStatusTest,
                                     public testing::WithParamInterface<FailureCase> {};

TEST_P(LayerNormBackwardFailureTest, ReportsOutputFailureFromFirstPhase)
{
    const auto [fused, output, failure] = GetParam();
    fault.failure = failure;
    fault.failedOutput = output;
    EXPECT_EQ(Run(fused, {true, true, true}), ACLNN_ERR_INNER_NULLPTR);
    ExpectBranch(fused);
    EXPECT_EQ(fault.failureHits, 1U);
    for (size_t index = 0; index < OUTPUT_COUNT; ++index) {
        const size_t casts = index < output || (index == output && failure != Failure::TEMP_RESULT) ? 1 : 0;
        const size_t copies = index < output || (index == output && failure == Failure::VIEW_COPY) ? 1 : 0;
        EXPECT_EQ(fault.castCalls[index], casts) << "output=" << index;
        EXPECT_EQ(fault.copyCalls[index], copies) << "output=" << index;
    }
}

std::string FailureCaseName(const testing::TestParamInfo<FailureCase>& info)
{
    const auto [fused, output, failure] = info.param;
    static const std::array<const char*, OUTPUT_COUNT> names = {"Dx", "Dw", "Db"};
    const char* failureName = failure == Failure::TEMP_RESULT ? "NullResult" :
                              failure == Failure::CAST        ? "CastFailure" :
                                                                "ViewCopyFailure";
    return std::string(fused ? "Fused_" : "Split_") + names[output] + "_" + failureName;
}

INSTANTIATE_TEST_SUITE_P(AllOutputs, LayerNormBackwardFailureTest,
                         testing::Combine(testing::Bool(), testing::Values(size_t{0}, size_t{1}, size_t{2}),
                                          testing::Values(Failure::TEMP_RESULT, Failure::CAST, Failure::VIEW_COPY)),
                         FailureCaseName);

class LayerNormBackwardMaskedOutputTest : public LayerNormBackwardStatusTest,
                                          public testing::WithParamInterface<std::tuple<bool, size_t>> {};

TEST_P(LayerNormBackwardMaskedOutputTest, IgnoresNullResultAndNullDestinationForDisabledOutput)
{
    const auto [fused, output] = GetParam();
    fault.failure = Failure::TEMP_RESULT;
    fault.failedOutput = output;
    std::vector<bool> mask(OUTPUT_COUNT, true);
    mask[output] = false;
    EXPECT_EQ(Run(fused, mask), ACLNN_SUCCESS);
    ExpectBranch(fused);
    EXPECT_EQ(fault.failureHits, 1U);
    for (size_t index = 0; index < OUTPUT_COUNT; ++index) {
        EXPECT_EQ(fault.castCalls[index], mask[index] ? 1U : 0U);
        EXPECT_EQ(fault.copyCalls[index], mask[index] ? 1U : 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(AllOutputs, LayerNormBackwardMaskedOutputTest,
                         testing::Combine(testing::Bool(), testing::Values(size_t{0}, size_t{1}, size_t{2})));

TEST_F(LayerNormBackwardStatusTest, PreservesSuccessfulFirstPhaseOnBothBranches)
{
    for (bool fused : {false, true}) {
        fault = FaultState{};
        EXPECT_EQ(Run(fused, {true, true, true}), ACLNN_SUCCESS);
        ExpectBranch(fused);
        EXPECT_EQ(fault.failureHits, 0U);
        for (size_t index = 0; index < OUTPUT_COUNT; ++index) {
            EXPECT_EQ(fault.castCalls[index], 1U);
            EXPECT_EQ(fault.copyCalls[index], 1U);
        }
    }
}

TEST_F(LayerNormBackwardStatusTest, AllDisabledOutputsSkipComputation)
{
    for (bool fused : {false, true}) {
        fault = FaultState{};
        EXPECT_EQ(Run(fused, {false, false, false}), ACLNN_SUCCESS);
        EXPECT_EQ(fault.fusedCalls, 0U);
        EXPECT_EQ(fault.splitCalls, 0U);
        EXPECT_EQ(fault.castCalls, (std::array<size_t, OUTPUT_COUNT>{0, 0, 0}));
        EXPECT_EQ(fault.copyCalls, (std::array<size_t, OUTPUT_COUNT>{0, 0, 0}));
    }
}
} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
