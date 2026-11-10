/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "aclnn_chunk_loss_backward.h"
#include "chunk_loss_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include <limits>
using namespace op;
namespace {
struct Inputs {
    const aclTensor *hidden, *weight, *labels, *alpha, *max, *sum, *grad;
};
bool HasShape(const aclTensor* t, const Shape& shape) { return t->GetViewShape() == shape; }
bool CheckShape(const Inputs& x, const aclTensor* out)
{
    if (x.hidden->GetViewShape().GetDimNum() != 2 || x.weight->GetViewShape().GetDimNum() != 2) {
        return false;
    }
    int64_t n = x.hidden->GetViewShape()[0], h = x.hidden->GetViewShape()[1];
    int64_t v = x.weight->GetViewShape()[0];
    if (n <= 0 || h <= 0 || v <= 0 || n > INT32_MAX || h > INT32_MAX || v > INT32_MAX) {
        return false;
    }
    // Guard tensor bytes and the int64 element offsets used by the kernel.
    constexpr int64_t limit = std::numeric_limits<int64_t>::max() / sizeof(float);
    if (n > limit / h || v > limit / h) {
        return false;
    }
    return HasShape(x.weight, {v, h}) && HasShape(x.labels, {n}) && HasShape(x.max, {n}) && HasShape(x.sum, {n}) &&
           HasShape(x.alpha, {1}) && HasShape(x.grad, {1}) && HasShape(out, {v, h});
}
aclnnStatus CheckParams(const Inputs& x, aclTensor* out)
{
    for (auto t : {x.hidden, x.weight, x.labels, x.alpha, x.max, x.sum, x.grad, static_cast<const aclTensor*>(out)}) {
        OP_CHECK_NULL(t, return ACLNN_ERR_PARAM_NULLPTR);
        OP_CHECK(t->GetStorageFormat() == Format::FORMAT_ND && IsContiguous(t),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ChunkLossBackward requires contiguous ND tensors."),
                 return ACLNN_ERR_PARAM_INVALID);
    }
    for (auto t : {x.hidden, x.weight, x.labels, x.alpha, x.max, x.sum, x.grad}) {
        OP_CHECK(t != out, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Output must not alias inputs."),
                 return ACLNN_ERR_PARAM_INVALID);
    }
    auto type = x.hidden->GetDataType();
    OP_CHECK((type == DataType::DT_FLOAT16 || type == DataType::DT_BF16) && x.weight->GetDataType() == type &&
                 out->GetDataType() == type && x.labels->GetDataType() == DataType::DT_INT64 &&
                 x.alpha->GetDataType() == DataType::DT_FLOAT && x.max->GetDataType() == DataType::DT_FLOAT &&
                 x.sum->GetDataType() == DataType::DT_FLOAT && x.grad->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ChunkLossBackward dtype combination is invalid."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(CheckShape(x, out), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ChunkLossBackward shape mismatch."),
             return ACLNN_ERR_PARAM_INVALID);
    auto soc = GetCurrentPlatformInfo().GetSocVersion();
    OP_CHECK(soc == SocVersion::ASCEND910B || soc == SocVersion::ASCEND910_93 || soc == SocVersion::ASCEND950,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ChunkLossBackward requires A2, A3 or A5."),
             return ACLNN_ERR_PARAM_INVALID);
    // Device values (labels, alpha and caches) are caller preconditions: no D2H here.
    return ACLNN_SUCCESS;
}

} // namespace
extern "C" aclnnStatus aclnnChunkLossBackwardGetWorkspaceSize(const aclTensor* hidden, const aclTensor* weight,
                                                              const aclTensor* labels, const aclTensor* alpha,
                                                              const aclTensor* savedMax, const aclTensor* savedSum,
                                                              const aclTensor* gradOutput, aclTensor* gradWeightOut,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnChunkLossBackward, DFX_IN(hidden, weight, labels, alpha, savedMax, savedSum, gradOutput),
                   DFX_OUT(gradWeightOut));
    Inputs x{hidden, weight, labels, alpha, savedMax, savedSum, gradOutput};
    auto status = CheckParams(x, gradWeightOut);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    auto e = CREATE_EXECUTOR();
    CHECK_RET(e.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    // ACLNN callers may use a flat storage shape with a multidimensional view.
    // Contiguous canonicalizes that metadata (and the data pointer/view offset)
    // before the native kernel's tiling reads the storage shapes.
    Inputs contiguous{l0op::Contiguous(hidden, e.get()),    l0op::Contiguous(weight, e.get()),
                      l0op::Contiguous(labels, e.get()),    l0op::Contiguous(alpha, e.get()),
                      l0op::Contiguous(savedMax, e.get()),  l0op::Contiguous(savedSum, e.get()),
                      l0op::Contiguous(gradOutput, e.get())};
    CHECK_RET(contiguous.hidden && contiguous.weight && contiguous.labels && contiguous.alpha && contiguous.max &&
                  contiguous.sum && contiguous.grad,
              ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::ChunkLossGrad(contiguous.hidden, contiguous.weight, contiguous.labels, contiguous.alpha,
                                      contiguous.max, contiguous.sum, contiguous.grad, e.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, gradWeightOut, e.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = e->GetWorkspaceSize();
    e.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnChunkLossBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkLossBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
