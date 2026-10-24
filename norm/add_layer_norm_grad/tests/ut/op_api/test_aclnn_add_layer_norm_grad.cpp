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
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_add_layer_norm_grad.h"
#include "op_api_ut_common/tensor_desc.h"

// 编译同一入口源码并局部替换inner，检查首段拒绝发生在自动入口调用之前。
#define aclnnAddLayerNormGradGetWorkspaceSize AddLayerNormGradGetWorkspaceSizeForTest
#define aclnnAddLayerNormGrad AddLayerNormGradForTest
#define aclnnInnerAddLayerNormGradGetWorkspaceSize AddLayerNormGradInnerGetWorkspaceSizeStub
#define aclnnInnerAddLayerNormGrad AddLayerNormGradInnerStub
#include "../../../op_host/op_api/aclnn_add_layer_norm_grad.cpp"
#undef aclnnAddLayerNormGradGetWorkspaceSize
#undef aclnnAddLayerNormGrad
#undef aclnnInnerAddLayerNormGradGetWorkspaceSize
#undef aclnnInnerAddLayerNormGrad

namespace {
using TensorOwner = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
using TensorArgs = std::array<const aclTensor*, 10>;
constexpr size_t DY_INDEX = 0;
constexpr size_t X1_INDEX = 1;
constexpr size_t X2_INDEX = 2;
constexpr size_t RSTD_INDEX = 3;
constexpr size_t MEAN_INDEX = 4;
constexpr size_t GAMMA_INDEX = 5;
constexpr size_t DSUM_INDEX = 6;
constexpr size_t DX_INDEX = 7;
constexpr size_t DGAMMA_INDEX = 8;
constexpr size_t DBETA_INDEX = 9;

struct InnerCalls {
    uint32_t getWorkspaceCalls = 0;
    uint32_t runCalls = 0;
    aclnnStatus getWorkspaceStatus = ACLNN_SUCCESS;
    aclnnStatus runStatus = ACLNN_SUCCESS;
    TensorArgs tensors{};
    uint64_t* workspaceSize = nullptr;
    aclOpExecutor** executor = nullptr;
    void* runWorkspace = nullptr;
    uint64_t runWorkspaceSize = 0;
    aclOpExecutor* runExecutor = nullptr;
    aclrtStream runStream = nullptr;
};

InnerCalls innerCalls;

struct InputsAndOutputs {
    TensorOwner dy;
    TensorOwner x1;
    TensorOwner x2;
    TensorOwner rstd;
    TensorOwner mean;
    TensorOwner gamma;
    TensorOwner dx;
    TensorOwner dgamma;
    TensorOwner dbeta;

    InputsAndOutputs(const std::vector<int64_t>& shape = {2, 8}, const std::vector<int64_t>& gammaShape = {8},
                     const std::vector<int64_t>& statsShape = {2, 1}, aclDataType dtype = ACL_FLOAT)
        : dy(TensorDesc(shape, dtype, ACL_FORMAT_ND).ToAclType()),
          x1(TensorDesc(shape, dtype, ACL_FORMAT_ND).ToAclType()),
          x2(TensorDesc(shape, dtype, ACL_FORMAT_ND).ToAclType()),
          rstd(TensorDesc(statsShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType()),
          mean(TensorDesc(statsShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType()),
          gamma(TensorDesc(gammaShape, dtype, ACL_FORMAT_ND).ToAclType()),
          dx(TensorDesc(shape, dtype, ACL_FORMAT_ND).ToAclType()),
          dgamma(TensorDesc(gammaShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType()),
          dbeta(TensorDesc(gammaShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType())
    {}

    TensorArgs Args(const aclTensor* dsum = nullptr) const
    {
        return {dy.get(),    x1.get(), x2.get(), rstd.get(),   mean.get(),
                gamma.get(), dsum,     dx.get(), dgamma.get(), dbeta.get()};
    }
};

using GetWorkspaceFunc = decltype(&aclnnAddLayerNormGradGetWorkspaceSize);

aclnnStatus CallGetWorkspace(GetWorkspaceFunc func, const TensorArgs& tensors, uint64_t* workspaceSize,
                             aclOpExecutor** executor)
{
    return func(tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6], tensors[7],
                tensors[8], tensors[9], workspaceSize, executor);
}

class AddLayerNormGradApiTest : public testing::Test {
protected:
    void SetUp() override { innerCalls = InnerCalls{}; }

    aclnnStatus Call(const TensorArgs& tensors)
    {
        return CallGetWorkspace(AddLayerNormGradGetWorkspaceSizeForTest, tensors, &workspaceSize, &executor);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
};
} // namespace

extern "C" aclnnStatus AddLayerNormGradInnerGetWorkspaceSizeStub(const aclTensor* dy, const aclTensor* x1,
                                                                 const aclTensor* x2, const aclTensor* rstd,
                                                                 const aclTensor* mean, const aclTensor* gamma,
                                                                 const aclTensor* dsum, const aclTensor* dx,
                                                                 const aclTensor* dgamma, const aclTensor* dbeta,
                                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
{
    ++innerCalls.getWorkspaceCalls;
    innerCalls.tensors = {dy, x1, x2, rstd, mean, gamma, dsum, dx, dgamma, dbeta};
    innerCalls.workspaceSize = workspaceSize;
    innerCalls.executor = executor;
    *workspaceSize = 4096;
    *executor = nullptr;
    return innerCalls.getWorkspaceStatus;
}

extern "C" aclnnStatus AddLayerNormGradInnerStub(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                 aclrtStream stream)
{
    ++innerCalls.runCalls;
    innerCalls.runWorkspace = workspace;
    innerCalls.runWorkspaceSize = workspaceSize;
    innerCalls.runExecutor = executor;
    innerCalls.runStream = stream;
    return innerCalls.runStatus;
}

TEST_F(AddLayerNormGradApiTest, RejectsDifferentDsumShapesBeforeInner)
{
    InputsAndOutputs tensors;
    const std::vector<std::vector<int64_t>> invalidShapes = {{2, 7},  {1, 8}, {2, 1},    {8},   {2, 9},
                                                             {1, 16}, {4, 4}, {1, 2, 8}, {0, 8}};
    for (const auto& shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        auto dsum = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        EXPECT_EQ(Call(tensors.Args(dsum.get())), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsInputAndDxShapeMismatchesBeforeInner)
{
    InputsAndOutputs tensors;
    const std::vector<std::vector<int64_t>> invalidShapes = {{16}, {4, 4}, {2, 7}};
    for (const size_t index : {DY_INDEX, X1_INDEX, X2_INDEX, DX_INDEX}) {
        SCOPED_TRACE(index);
        for (const auto& shape : invalidShapes) {
            SCOPED_TRACE(testing::PrintToString(shape));
            auto replacement = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
            auto args = tensors.Args();
            args[index] = replacement.get();
            EXPECT_EQ(Call(args), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
        }
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsParameterGradientShapeMismatchesBeforeInner)
{
    InputsAndOutputs tensors;
    const std::vector<std::vector<int64_t>> invalidShapes = {{1, 8}, {4}};
    for (const size_t index : {DGAMMA_INDEX, DBETA_INDEX}) {
        SCOPED_TRACE(index);
        for (const auto& shape : invalidShapes) {
            SCOPED_TRACE(testing::PrintToString(shape));
            auto replacement = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
            auto args = tensors.Args();
            args[index] = replacement.get();
            EXPECT_EQ(Call(args), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
        }
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsDifferentMeanAndRstdShapesBeforeInner)
{
    InputsAndOutputs tensors;
    const std::vector<std::vector<int64_t>> invalidShapes = {{2}, {1, 2}};
    for (const size_t index : {RSTD_INDEX, MEAN_INDEX}) {
        SCOPED_TRACE(index);
        for (const auto& shape : invalidShapes) {
            SCOPED_TRACE(testing::PrintToString(shape));
            auto replacement = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
            auto args = tensors.Args();
            args[index] = replacement.get();
            EXPECT_EQ(Call(args), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
        }
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsStatisticRankMismatchBeforeInner)
{
    const std::vector<std::vector<int64_t>> invalidShapes = {{}, {2}, {1, 2, 1}};
    for (const auto& shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        InputsAndOutputs tensors({2, 8}, {8}, shape);
        EXPECT_EQ(Call(tensors.Args()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsStatisticPrefixAndNormalizedAxisMismatchesBeforeInner)
{
    const std::vector<std::vector<int64_t>> invalidShapes = {
        {1, 3, 1, 1}, {2, 1, 1, 1}, {3, 2, 1, 1}, {2, 3, 2, 1}, {2, 3, 1, 8}};
    for (const auto& shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        InputsAndOutputs tensors({2, 3, 4, 8}, {4, 8}, shape);
        EXPECT_EQ(Call(tensors.Args()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsGammaTrailingAxisMismatchesBeforeInner)
{
    const std::vector<std::vector<int64_t>> invalidShapes = {{2, 8}, {4, 7}, {2, 16}};
    for (const auto& shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        InputsAndOutputs tensors({2, 4, 8}, shape, {2, 1, 1});
        EXPECT_EQ(Call(tensors.Args()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, RejectsGammaRankExceedingDyBeforeInner)
{
    InputsAndOutputs tensors({8}, {1, 8}, {1});
    EXPECT_EQ(Call(tensors.Args()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
}

TEST_F(AddLayerNormGradApiTest, RejectsScalarAndExcessiveDyAndGammaRanksBeforeInner)
{
    for (const auto rank : {0U, 9U}) {
        SCOPED_TRACE(rank);
        std::vector<int64_t> shape(rank, 1);
        InputsAndOutputs invalidDy(shape, {1}, shape);
        EXPECT_EQ(Call(invalidDy.Args()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);

        InputsAndOutputs invalidGamma({1, 1, 1, 1, 1, 1, 1, 1}, shape, {1, 1, 1, 1, 1, 1, 1, 1});
        EXPECT_EQ(Call(invalidGamma.Args()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, NullDsumIsPassedToInner)
{
    InputsAndOutputs tensors;
    const auto args = tensors.Args();
    EXPECT_EQ(Call(args), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 1);
    EXPECT_EQ(innerCalls.tensors, args);
    EXPECT_EQ(innerCalls.workspaceSize, &workspaceSize);
    EXPECT_EQ(innerCalls.executor, &executor);
    EXPECT_EQ(workspaceSize, 4096);
}

TEST_F(AddLayerNormGradApiTest, MatchingNoncontiguousDsumUsesViewShape)
{
    InputsAndOutputs tensors;
    auto dsum = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {8, 2}).ToAclType();
    const auto args = tensors.Args(dsum.get());
    EXPECT_EQ(dsum->GetViewShape(), tensors.dy->GetViewShape());
    EXPECT_NE(dsum->GetStorageShape(), tensors.dy->GetStorageShape());
    EXPECT_EQ(Call(args), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 1);
    EXPECT_EQ(innerCalls.tensors, args);
}

TEST_F(AddLayerNormGradApiTest, MatchingNoncontiguousInputsAndOutputsUseViewShapes)
{
    const std::array<std::vector<int64_t>, 10> shapes = {
        {{2, 8}, {2, 8}, {2, 8}, {2, 1}, {2, 1}, {8}, {2, 8}, {2, 8}, {8}, {8}}};
    std::vector<TensorOwner> owners;
    owners.reserve(shapes.size());
    TensorArgs args{};
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto storageShape = shapes[i];
        storageShape.back() *= 2;
        std::vector<int64_t> strides(shapes[i].size(), 2);
        for (size_t j = strides.size() - 1; j > 0; --j) {
            strides[j - 1] = strides[j] * shapes[i][j];
        }
        owners.emplace_back(TensorDesc(shapes[i], ACL_FLOAT, ACL_FORMAT_ND, strides, 1, storageShape).ToAclType());
        args[i] = owners.back().get();
        EXPECT_NE(args[i]->GetViewShape(), args[i]->GetStorageShape());
    }
    EXPECT_EQ(Call(args), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 1);
    EXPECT_EQ(innerCalls.tensors, args);
}

TEST_F(AddLayerNormGradApiTest, MismatchingViewIsRejectedEvenWhenStorageMatches)
{
    InputsAndOutputs tensors;
    auto x1 = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND, {4, 1}, 0, {2, 8}).ToAclType();
    auto args = tensors.Args();
    args[X1_INDEX] = x1.get();
    EXPECT_EQ(x1->GetStorageShape(), tensors.dy->GetStorageShape());
    EXPECT_NE(x1->GetViewShape(), tensors.dy->GetViewShape());
    EXPECT_EQ(Call(args), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
}

TEST_F(AddLayerNormGradApiTest, MatchingDsumPreservesSupportedDtypes)
{
    for (const auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(dtype);
        InputsAndOutputs tensors({2, 8}, {8}, {2, 1}, dtype);
        auto dsum = TensorDesc({2, 8}, dtype, ACL_FORMAT_ND).ToAclType();
        const auto args = tensors.Args(dsum.get());
        EXPECT_EQ(Call(args), ACLNN_SUCCESS);
        EXPECT_EQ(innerCalls.tensors, args);
    }
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 3);
}

TEST_F(AddLayerNormGradApiTest, MatchingRankOneAndMultidimensionalGammaArePassedThrough)
{
    InputsAndOutputs rankOne({8}, {8}, {1});
    auto dsum1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Call(rankOne.Args(dsum1.get())), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.tensors, rankOne.Args(dsum1.get()));

    InputsAndOutputs multiGamma({2, 4, 8}, {4, 8}, {2, 1, 1});
    auto dsum2 = TensorDesc({2, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Call(multiGamma.Args(dsum2.get())), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.tensors, multiGamma.Args(dsum2.get()));
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 2);
}

TEST_F(AddLayerNormGradApiTest, MatchingRankEightAndFullShapeGammaArePassedThrough)
{
    const std::vector<int64_t> shape = {2, 1, 1, 1, 1, 1, 4, 8};
    InputsAndOutputs tensors(shape, shape, {1, 1, 1, 1, 1, 1, 1, 1});
    EXPECT_EQ(Call(tensors.Args()), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 1);
    EXPECT_EQ(innerCalls.tensors, tensors.Args());
}

TEST_F(AddLayerNormGradApiTest, EmptyShapesPreserveInnerBehavior)
{
    InputsAndOutputs emptyBatch({0, 8}, {8}, {0, 1});
    innerCalls.getWorkspaceStatus = ACLNN_ERR_INNER_TILING_ERROR;
    EXPECT_EQ(Call(emptyBatch.Args()), ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(innerCalls.tensors, emptyBatch.Args());

    InputsAndOutputs emptyBatchAndNorm({0, 0}, {0}, {0, 1});
    innerCalls.getWorkspaceStatus = ACLNN_SUCCESS;
    EXPECT_EQ(Call(emptyBatchAndNorm.Args()), ACLNN_SUCCESS);
    EXPECT_EQ(innerCalls.tensors, emptyBatchAndNorm.Args());
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 2);
}

TEST_F(AddLayerNormGradApiTest, RequiredNullptrTakesPriorityOverDsumMismatch)
{
    InputsAndOutputs tensors;
    auto dsum = TensorDesc({2, 7}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    for (size_t i = 0; i < tensors.Args().size(); ++i) {
        if (i == DSUM_INDEX) {
            continue;
        }
        SCOPED_TRACE(i);
        auto args = tensors.Args(dsum.get());
        args[i] = nullptr;
        EXPECT_EQ(Call(args), ACLNN_ERR_PARAM_NULLPTR);
        EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
    }
}

TEST_F(AddLayerNormGradApiTest, CommonOutputNullptrIsRejectedBeforeInner)
{
    InputsAndOutputs tensors;
    auto dsum = TensorDesc({2, 7}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    const auto args = tensors.Args(dsum.get());
    EXPECT_EQ(CallGetWorkspace(AddLayerNormGradGetWorkspaceSizeForTest, args, nullptr, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(CallGetWorkspace(AddLayerNormGradGetWorkspaceSizeForTest, args, &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 0);
}

TEST_F(AddLayerNormGradApiTest, InnerGetWorkspaceErrorIsReturnedUnchanged)
{
    InputsAndOutputs tensors;
    innerCalls.getWorkspaceStatus = ACLNN_ERR_INNER_TILING_ERROR;
    EXPECT_EQ(Call(tensors.Args()), ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(innerCalls.getWorkspaceCalls, 1);
}

TEST_F(AddLayerNormGradApiTest, SecondPhaseDelegatesArgumentsAndStatus)
{
    int workspace = 0;
    innerCalls.runStatus = ACLNN_ERR_RUNTIME_ERROR;
    EXPECT_EQ(AddLayerNormGradForTest(&workspace, sizeof(workspace), executor, nullptr), ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(innerCalls.runCalls, 1);
    EXPECT_EQ(innerCalls.runWorkspace, &workspace);
    EXPECT_EQ(innerCalls.runWorkspaceSize, sizeof(workspace));
    EXPECT_EQ(innerCalls.runExecutor, executor);
    EXPECT_EQ(innerCalls.runStream, nullptr);
}

TEST_F(AddLayerNormGradApiTest, PublicEntryRejectsInvalidShapes)
{
    InputsAndOutputs tensors;
    const std::vector<std::pair<size_t, std::vector<int64_t>>> invalidShapes = {
        {DY_INDEX, {4, 4}}, {X1_INDEX, {16}},      {X2_INDEX, {2, 7}}, {RSTD_INDEX, {2}},      {MEAN_INDEX, {1, 2}},
        {GAMMA_INDEX, {4}}, {DSUM_INDEX, {1, 16}}, {DX_INDEX, {4, 4}}, {DGAMMA_INDEX, {1, 8}}, {DBETA_INDEX, {4}}};
    for (const auto& invalid : invalidShapes) {
        SCOPED_TRACE(invalid.first);
        auto replacement = TensorDesc(invalid.second, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto args = tensors.Args();
        args[invalid.first] = replacement.get();
        EXPECT_EQ(CallGetWorkspace(aclnnAddLayerNormGradGetWorkspaceSize, args, &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
}
