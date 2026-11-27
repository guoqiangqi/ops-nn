/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fused_gate_matmul_sigmoid_mul.h"

#include <initializer_list>
#include "../fused_gate_matmul_sigmoid_mul_shape.h"
#include "fused_gate_matmul_sigmoid_mul.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* attention, const aclTensor* y)
{
    if (x == nullptr || weight == nullptr || attention == nullptr || y == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "x, weight, attention and y are required.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "FusedGateMatmulSigmoidMul requires Ascend 950.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    for (const aclTensor* tensor : {x, weight, attention, y}) {
        if (tensor->GetDataType() != DataType::DT_BF16 || tensor->GetStorageFormat() != Format::FORMAT_ND) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x, weight, attention and y must be BF16 ND tensors.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (!FGM::CheckConcreteShapes(x->GetViewShape(), weight->GetViewShape(), attention->GetViewShape()) ||
        attention->GetViewShape() != y->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Expected x [M,K], weight [N,K], attention and y [M,N,D], with N <= 128 and K <= 65535.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnFusedGateMatmulSigmoidMulGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                           const aclTensor* attention, const aclTensor* y,
                                                           uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedGateMatmulSigmoidMul, DFX_IN(x, weight, attention), DFX_OUT(y));
    CHECK_RET(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    const auto status = CheckParams(x, weight, attention, y);
    CHECK_RET(status == ACLNN_SUCCESS, status);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (y->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    auto weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
    auto attentionContiguous = l0op::Contiguous(attention, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr && weightContiguous != nullptr && attentionContiguous != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    const bool directOutput = IsContiguous(y) && y->GetViewShape() == y->GetStorageShape() && y->GetViewOffset() == 0;
    const aclTensor* result = directOutput ?
                                  y :
                                  uniqueExecutor->AllocTensor(y->GetViewShape(), DataType::DT_BF16, Format::FORMAT_ND);
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const auto launchStatus = l0op::FusedGateMatmulSigmoidMul(xContiguous, weightContiguous, attentionContiguous,
                                                              result, uniqueExecutor.get());
    CHECK_RET(launchStatus == ACLNN_SUCCESS, launchStatus);
    if (!directOutput) {
        CHECK_RET(l0op::ViewCopy(result, y, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGateMatmulSigmoidMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedGateMatmulSigmoidMul);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
