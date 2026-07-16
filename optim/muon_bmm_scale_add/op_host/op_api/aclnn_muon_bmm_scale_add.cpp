/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include "aclnn_muon_bmm_scale_add.h"

#include <cstdint>
#include <limits>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "muon_bmm_scale_add.h"
#include "op_api/aclnn_util.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {

constexpr const char* OP_NAME = "aclnnMuonBmmScaleAdd";
constexpr size_t EXPECTED_RANK = 3;
constexpr uint64_t BF16_BYTES = 2;

struct StorageSpan {
    uint64_t begin;
    uint64_t end;
};

bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& out)
{
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& out)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(bias, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

bool CheckSoc()
{
    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510) {
        OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "%s only supports DAV_3510/Ascend950.", OP_NAME);
        return false;
    }
    return true;
}

bool CheckShape(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    const auto& x1Shape = x1->GetViewShape();
    const auto& x2Shape = x2->GetViewShape();
    const auto& biasShape = bias->GetViewShape();
    const auto& yShape = y->GetViewShape();
    OP_CHECK(x1Shape.GetDimNum() == EXPECTED_RANK && x2Shape.GetDimNum() == EXPECTED_RANK &&
                 biasShape.GetDimNum() == EXPECTED_RANK && yShape.GetDimNum() == EXPECTED_RANK,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "%s only supports rank-3 tensors: x1=%zuD, x2=%zuD, bias=%zuD, y=%zuD.", OP_NAME,
                     x1Shape.GetDimNum(), x2Shape.GetDimNum(), biasShape.GetDimNum(), yShape.GetDimNum()),
             return false);

    const int64_t batch = x1Shape.GetDim(0);
    const int64_t m = x1Shape.GetDim(1);
    const int64_t k = x1Shape.GetDim(2);
    const int64_t n = x2Shape.GetDim(2);
    OP_CHECK(batch > 0 && m > 0 && n > 0 && k > 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires positive Batch/M/N/K, got B=%ld, M=%ld, N=%ld, K=%ld.",
                     OP_NAME, batch, m, n, k),
             return false);

    OP_CHECK(x2Shape.GetDim(0) == batch,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s batch mismatch: x1.B=%ld, x2.B=%ld.", OP_NAME, batch,
                     x2Shape.GetDim(0)),
             return false);
    OP_CHECK(x2Shape.GetDim(1) == k,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s K mismatch: x1.K=%ld, x2.K=%ld.", OP_NAME, k,
                     x2Shape.GetDim(1)),
             return false);
    OP_CHECK(biasShape.GetDim(0) == batch && biasShape.GetDim(1) == m && biasShape.GetDim(2) == n,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "%s bias shape mismatch: expected [%ld,%ld,%ld], got [%ld,%ld,%ld].", OP_NAME, batch, m, n,
                     biasShape.GetDim(0), biasShape.GetDim(1), biasShape.GetDim(2)),
             return false);
    OP_CHECK(yShape.GetDim(0) == batch && yShape.GetDim(1) == m && yShape.GetDim(2) == n,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "%s output y shape mismatch: expected [%ld,%ld,%ld], got [%ld,%ld,%ld].", OP_NAME, batch, m, n,
                     yShape.GetDim(0), yShape.GetDim(1), yShape.GetDim(2)),
             return false);

    uint64_t tmp = 0;
    uint64_t count = 0;
    OP_CHECK(CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(m), tmp) &&
                 CheckedMul(tmp, static_cast<uint64_t>(k), count) && CheckedMul(count, BF16_BYTES, tmp) &&
                 CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(k), tmp) &&
                 CheckedMul(tmp, static_cast<uint64_t>(n), count) && CheckedMul(count, BF16_BYTES, tmp) &&
                 CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(m), tmp) &&
                 CheckedMul(tmp, static_cast<uint64_t>(n), count) && CheckedMul(count, BF16_BYTES, tmp),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "%s tensor byte-size calculation overflowed for B=%ld, M=%ld, N=%ld, K=%ld.", OP_NAME, batch, m,
                     n, k),
             return false);
    return true;
}

bool CheckDtype(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclScalar* beta,
                const aclTensor* y)
{
    OP_CHECK(x1->GetDataType() == DataType::DT_BF16 && x2->GetDataType() == DataType::DT_BF16 &&
                 bias->GetDataType() == DataType::DT_BF16 && y->GetDataType() == DataType::DT_BF16,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "%s only supports BF16 tensors: x1=%s, x2=%s, bias=%s, y=%s.", OP_NAME,
                     op::ToString(x1->GetDataType()).GetString(), op::ToString(x2->GetDataType()).GetString(),
                     op::ToString(bias->GetDataType()).GetString(), op::ToString(y->GetDataType()).GetString()),
             return false);
    OP_CHECK(beta == nullptr || beta->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s beta must be a float32 aclScalar, got %s.", OP_NAME,
                     op::ToString(beta->GetDataType()).GetString()),
             return false);
    return true;
}

bool CheckFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    const aclTensor* tensors[] = {x1, x2, bias, y};
    const char* names[] = {"x1", "x2", "bias", "y"};
    for (size_t i = 0; i < 4; ++i) {
        OP_CHECK(tensors[i]->GetViewFormat() == Format::FORMAT_ND &&
                     tensors[i]->GetStorageFormat() == Format::FORMAT_ND,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "%s requires %s view/storage format ND, got view=%s, storage=%s.", OP_NAME, names[i],
                         op::ToString(tensors[i]->GetViewFormat()).GetString(),
                         op::ToString(tensors[i]->GetStorageFormat()).GetString()),
                 return false);
    }
    OP_CHECK(IsContiguous(y), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires contiguous output y.", OP_NAME),
             return false);
    return true;
}

bool GetConservativeStorageSpan(const aclTensor* tensor, StorageSpan& span, const char*& failureReason)
{
    const int64_t storageElements = tensor->GetStorageShape().GetShapeSize();
    if (storageElements <= 0 || tensor->GetData() == nullptr) {
        failureReason = "storage shape is empty or data pointer is null";
        return false;
    }
    uint64_t storageBytes = 0;
    if (!CheckedMul(static_cast<uint64_t>(storageElements), BF16_BYTES, storageBytes)) {
        failureReason = "storage byte-size calculation overflowed";
        return false;
    }
    span.begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->GetData()));
    if (!CheckedAdd(span.begin, storageBytes, span.end)) {
        failureReason = "storage address range overflowed";
        return false;
    }
    return true;
}

bool CheckNoOutputOverlap(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    StorageSpan ySpan{};
    const char* failureReason = nullptr;
    if (!GetConservativeStorageSpan(y, ySpan, failureReason)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s failed to determine y storage span: %s.", OP_NAME, failureReason);
        return false;
    }
    const aclTensor* inputs[] = {x1, x2, bias};
    const char* names[] = {"x1", "x2", "bias"};
    for (size_t i = 0; i < 3; ++i) {
        const aclTensor* input = inputs[i];
        StorageSpan inputSpan{};
        failureReason = nullptr;
        if (!GetConservativeStorageSpan(input, inputSpan, failureReason)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s failed to determine %s storage span: %s.", OP_NAME, names[i],
                    failureReason);
            return false;
        }
        if (ySpan.begin < inputSpan.end && inputSpan.begin < ySpan.end) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s storage overlap: y=[0x%lx,0x%lx], %s=[0x%lx,0x%lx].", OP_NAME,
                    ySpan.begin, ySpan.end, names[i], inputSpan.begin, inputSpan.end);
            return false;
        }
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclScalar* beta,
                        const aclTensor* y)
{
    CHECK_COND(CheckSoc(), ACLNN_ERR_RUNTIME_ERROR, "%s platform validation failed.", OP_NAME);
    CHECK_COND(CheckShape(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID, "%s shape validation failed.", OP_NAME);
    CHECK_COND(CheckDtype(x1, x2, bias, beta, y), ACLNN_ERR_PARAM_INVALID, "%s dtype validation failed.", OP_NAME);
    CHECK_COND(CheckFormat(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID, "%s format validation failed.", OP_NAME);
    CHECK_COND(CheckNoOutputOverlap(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID,
               "%s storage overlap validation failed.", OP_NAME);
    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                 float alpha, const aclScalar* beta, aclTensor* y,
                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnMuonBmmScaleAdd, DFX_IN(x1, x2, bias, alpha, beta), DFX_OUT(y));
    CHECK_COND(CheckNotNull(x1, x2, bias, y), ACLNN_ERR_PARAM_NULLPTR,
               "%s required tensor parameter validation failed.", OP_NAME);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_COND(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR,
               "%s failed to create aclOpExecutor.", OP_NAME);

    const aclTensor* x1Contiguous = l0op::Contiguous(x1, uniqueExecutor.get());
    CHECK_COND(x1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR, "%s failed to make x1 contiguous.", OP_NAME);
    const aclTensor* x2Contiguous = l0op::Contiguous(x2, uniqueExecutor.get());
    CHECK_COND(x2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR, "%s failed to make x2 contiguous.", OP_NAME);
    const aclTensor* biasContiguous = l0op::Contiguous(bias, uniqueExecutor.get());
    CHECK_COND(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR, "%s failed to make bias contiguous.", OP_NAME);

    aclnnStatus ret = CheckParams(x1, x2, bias, beta, y);
    CHECK_RET_CODE(ret, "%s parameter validation failed.", OP_NAME);

    const float betaValue = beta == nullptr ? 1.0F : beta->ToFloat();
    const aclTensor* result =
        l0op::MuonBmmScaleAdd(x1Contiguous, x2Contiguous, biasContiguous, alpha, betaValue, y, uniqueExecutor.get());
    CHECK_COND(result != nullptr, ACLNN_ERR_INNER_NULLPTR, "%s Level-0 operator construction failed.", OP_NAME);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMuonBmmScaleAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMuonBmmScaleAdd);
    const aclnnStatus ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    CHECK_RET_CODE(ret, "%s execution failed in CommonOpExecutorRun.", OP_NAME);
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
