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
        OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "%s only supports DAV_3510/Ascend950 in V1.", OP_NAME);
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
    if (x1Shape.GetDimNum() != EXPECTED_RANK || x2Shape.GetDimNum() != EXPECTED_RANK ||
        biasShape.GetDimNum() != EXPECTED_RANK || yShape.GetDimNum() != EXPECTED_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s only supports rank-3 tensors.", OP_NAME);
        return false;
    }

    const int64_t batch = x1Shape.GetDim(0);
    const int64_t m = x1Shape.GetDim(1);
    const int64_t k = x1Shape.GetDim(2);
    const int64_t n = x2Shape.GetDim(2);
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires Batch, M, N and K to be positive.", OP_NAME);
        return false;
    }

    if (x2Shape.GetDim(0) != batch || x2Shape.GetDim(1) != k || biasShape.GetDim(0) != batch ||
        biasShape.GetDim(1) != m || biasShape.GetDim(2) != n || yShape.GetDim(0) != batch || yShape.GetDim(1) != m ||
        yShape.GetDim(2) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s expects x1[B,M,K], x2[B,K,N], bias[B,M,N] and y[B,M,N] without broadcast.",
                OP_NAME);
        return false;
    }

    uint64_t tmp = 0;
    uint64_t count = 0;
    if (!CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(m), tmp) ||
        !CheckedMul(tmp, static_cast<uint64_t>(k), count) || !CheckedMul(count, BF16_BYTES, tmp) ||
        !CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(k), tmp) ||
        !CheckedMul(tmp, static_cast<uint64_t>(n), count) || !CheckedMul(count, BF16_BYTES, tmp) ||
        !CheckedMul(static_cast<uint64_t>(batch), static_cast<uint64_t>(m), tmp) ||
        !CheckedMul(tmp, static_cast<uint64_t>(n), count) || !CheckedMul(count, BF16_BYTES, tmp)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s tensor byte-size calculation overflowed.", OP_NAME);
        return false;
    }
    return true;
}

bool CheckDtype(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclScalar* beta,
                const aclTensor* y)
{
    if (x1->GetDataType() != DataType::DT_BF16 || x2->GetDataType() != DataType::DT_BF16 ||
        bias->GetDataType() != DataType::DT_BF16 || y->GetDataType() != DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s only supports BF16 tensors.", OP_NAME);
        return false;
    }
    if (beta != nullptr && beta->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s beta must be a float32 aclScalar.", OP_NAME);
        return false;
    }
    return true;
}

bool CheckFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    const aclTensor* tensors[] = {x1, x2, bias, y};
    for (const aclTensor* tensor : tensors) {
        if (tensor->GetViewFormat() != Format::FORMAT_ND || tensor->GetStorageFormat() != Format::FORMAT_ND) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s only supports ND view and storage formats.", OP_NAME);
            return false;
        }
    }
    if (!IsContiguous(y)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires contiguous output y.", OP_NAME);
        return false;
    }
    return true;
}

bool GetConservativeStorageSpan(const aclTensor* tensor, StorageSpan& span)
{
    const int64_t storageElements = tensor->GetStorageShape().GetShapeSize();
    if (storageElements <= 0 || tensor->GetData() == nullptr) {
        return false;
    }
    uint64_t storageBytes = 0;
    if (!CheckedMul(static_cast<uint64_t>(storageElements), BF16_BYTES, storageBytes)) {
        return false;
    }
    span.begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->GetData()));
    return CheckedAdd(span.begin, storageBytes, span.end);
}

bool CheckNoOutputOverlap(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    StorageSpan ySpan{};
    if (!GetConservativeStorageSpan(y, ySpan)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s failed to determine y storage span.", OP_NAME);
        return false;
    }
    const aclTensor* inputs[] = {x1, x2, bias};
    for (const aclTensor* input : inputs) {
        StorageSpan inputSpan{};
        if (!GetConservativeStorageSpan(input, inputSpan)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s failed to determine an input storage span.", OP_NAME);
            return false;
        }
        if (ySpan.begin < inputSpan.end && inputSpan.begin < ySpan.end) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s does not support storage overlap between y and inputs.", OP_NAME);
            return false;
        }
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclScalar* beta,
                        const aclTensor* y)
{
    CHECK_RET(CheckSoc(), ACLNN_ERR_RUNTIME_ERROR);
    CHECK_RET(CheckShape(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(x1, x2, bias, beta, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNoOutputOverlap(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID);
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
    CHECK_RET(CheckNotNull(x1, x2, bias, y), ACLNN_ERR_PARAM_NULLPTR);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const aclTensor* x1Contiguous = l0op::Contiguous(x1, uniqueExecutor.get());
    CHECK_RET(x1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* x2Contiguous = l0op::Contiguous(x2, uniqueExecutor.get());
    CHECK_RET(x2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* biasContiguous = l0op::Contiguous(bias, uniqueExecutor.get());
    CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    aclnnStatus ret = CheckParams(x1, x2, bias, beta, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    const bool hasBeta = beta != nullptr;
    const float betaValue = hasBeta ? beta->ToFloat() : 1.0F;
    const aclTensor* result = l0op::MuonBmmScaleAdd(x1Contiguous, x2Contiguous, biasContiguous, alpha, betaValue,
                                                    hasBeta, y, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMuonBmmScaleAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMuonBmmScaleAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
