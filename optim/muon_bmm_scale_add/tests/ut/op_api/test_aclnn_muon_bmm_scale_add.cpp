/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_muon_bmm_scale_add.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "register/op_impl_registry.h"

namespace ops {

ge::graphStatus InferShapeForMuonBmmScaleAddApiUt(gert::InferShapeContext* context)
{
    const gert::Shape* bias = context->GetInputShape(2);
    gert::Shape* y = context->GetOutputShape(0);
    if (bias == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y = *bias;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MuonBmmScaleAdd).InferShape(InferShapeForMuonBmmScaleAddApiUt);

} // namespace ops

namespace {

constexpr int64_t BATCH = 2;
constexpr int64_t M = 3;
constexpr int64_t N = 5;
constexpr int64_t K = 4;
constexpr float ALPHA = 0.5F;

using AclTensorPtr = std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)>;
using AclScalarPtr = std::unique_ptr<aclScalar, aclnnStatus (*)(const aclScalar*)>;

class TensorWithStorage {
public:
    explicit TensorWithStorage(const std::vector<int64_t>& shape)
        : shape_(shape), strides_(shape.size(), 1), data_(GetElementCount(shape)), tensor_(nullptr, aclDestroyTensor)
    {
        for (size_t i = shape_.size(); i > 1; --i) {
            strides_[i - 2] = shape_[i - 1] * strides_[i - 1];
        }
        tensor_.reset(aclCreateTensor(shape_.data(), shape_.size(), ACL_BF16, strides_.data(), 0, ACL_FORMAT_ND,
                                      shape_.data(), shape_.size(), data_.data()));
    }

    aclTensor* Get() const
    {
        return tensor_.get();
    }

private:
    static size_t GetElementCount(const std::vector<int64_t>& shape)
    {
        return std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1),
                               [](size_t lhs, int64_t rhs) { return lhs * static_cast<size_t>(rhs); });
    }

    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    std::vector<uint16_t> data_;
    AclTensorPtr tensor_;
};

aclnnStatus RunValidGetWorkspaceSize(bool withBeta, uint64_t* workspaceSize)
{
    TensorWithStorage x1({BATCH, M, K});
    TensorWithStorage x2({BATCH, K, N});
    TensorWithStorage bias({BATCH, M, N});
    TensorWithStorage y({BATCH, M, N});
    float betaValue = 0.25F;
    AclScalarPtr beta(aclCreateScalar(&betaValue, ACL_FLOAT), aclDestroyScalar);
    aclOpExecutor* executor = nullptr;

    const aclnnStatus ret = aclnnMuonBmmScaleAddGetWorkspaceSize(
        x1.Get(), x2.Get(), bias.Get(), ALPHA, withBeta ? beta.get() : nullptr, y.Get(), workspaceSize, &executor);
    std::unique_ptr<aclOpExecutor> executorGuard(executor);
    return ret;
}

TensorDesc MakeX1()
{
    return TensorDesc({BATCH, M, K}, ACL_BF16, ACL_FORMAT_ND);
}

TensorDesc MakeX2()
{
    return TensorDesc({BATCH, K, N}, ACL_BF16, ACL_FORMAT_ND);
}

TensorDesc MakeBias()
{
    return TensorDesc({BATCH, M, N}, ACL_BF16, ACL_FORMAT_ND);
}

TensorDesc MakeY()
{
    return TensorDesc({BATCH, M, N}, ACL_BF16, ACL_FORMAT_ND);
}

class L2MuonBmmScaleAddTest : public testing::Test {};

TEST_F(L2MuonBmmScaleAddTest, ValidInputWithBeta)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    uint64_t workspaceSize = UINT64_MAX;
    EXPECT_EQ(RunValidGetWorkspaceSize(true, &workspaceSize), ACLNN_SUCCESS);
    EXPECT_NE(workspaceSize, UINT64_MAX);
}

TEST_F(L2MuonBmmScaleAddTest, ValidInputWithoutBeta)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    uint64_t workspaceSize = UINT64_MAX;
    EXPECT_EQ(RunValidGetWorkspaceSize(false, &workspaceSize), ACLNN_SUCCESS);
    EXPECT_NE(workspaceSize, UINT64_MAX);
}

TEST_F(L2MuonBmmScaleAddTest, RejectNullRequiredTensor)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = MakeX1();
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;
    uint64_t workspaceSize = 0;

    auto nullX1 = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(nullptr, x2, bias, alpha, beta), OUTPUT(y));
    EXPECT_EQ(nullX1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullX2 = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, nullptr, bias, alpha, beta), OUTPUT(y));
    EXPECT_EQ(nullX2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullBias = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, nullptr, alpha, beta), OUTPUT(y));
    EXPECT_EQ(nullBias.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullY = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(nullptr));
    EXPECT_EQ(nullY.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2MuonBmmScaleAddTest, RejectNonRank3Tensor)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = TensorDesc({M, K}, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectNonPositiveDimension)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = TensorDesc({0, M, K}, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectShapeMismatch)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = MakeX1();
    auto x2 = TensorDesc({BATCH, K + 1, N}, ACL_BF16, ACL_FORMAT_ND);
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectTensorDtype)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = TensorDesc({BATCH, M, K}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectBetaDtype)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = MakeX1();
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F, ACL_FLOAT16);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectNonNdFormat)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = TensorDesc({BATCH, M, K}, ACL_BF16, ACL_FORMAT_NCHW);
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectNonContiguousOutput)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto x1 = MakeX1();
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = TensorDesc({BATCH, M, N}, ACL_BF16, ACL_FORMAT_ND, {M * N, N + 1, 1}, 0,
                        {BATCH, M, N + 1});
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2MuonBmmScaleAddTest, RejectUnsupportedPlatform)
{
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    auto x1 = MakeX1();
    auto x2 = MakeX2();
    auto bias = MakeBias();
    auto beta = ScalarDesc(0.25F);
    auto y = MakeY();
    constexpr float alpha = 0.5F;

    auto ut = OP_API_UT(aclnnMuonBmmScaleAdd, INPUT(x1, x2, bias, alpha, beta), OUTPUT(y));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_RUNTIME_ERROR);
}

} // namespace
