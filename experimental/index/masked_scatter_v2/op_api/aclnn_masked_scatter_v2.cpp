/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_masked_scatter_v2.cpp
 * \brief L1 two-stage implementation of MaskedScatterV2
 *
 * [workspace 零初始化说明] tiling 声明的 workspace 用作跨核计数槽（SyncAll flags + counts，
 * 大小 (coreNum*32+512)*4B，950PR 48 核上限 10240B）。框架不保证 workspace 清零，
 * 因此 RunKernel 在 ExecuteOp 前对前 kSyncWorkspaceBytes 字节做 aclrtMemsetAsync。
 */
#include "aclnn_masked_scatter_v2.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_utils.h"
#include "op_api/aclnn_util.h"
#include "masked_scatter_v2.h"

using namespace op;

namespace {
// 与 op_host tiling 的 WS_INT32_PER_CORE/WS_RESERVE_INT32 上限一致（64 核富余上限）
constexpr uint64_t kSyncWorkspaceBytes = (64U * 32U + 512U) * 4U;

// mask 相对 x 的可广播性校验（与 tiling 的 AnalyzeMaskLayout 一致；tiling 侧再做准入判定）
bool IsBroadcastableToX(const aclTensor* x, const aclTensor* mask)
{
    const auto& xShape = x->GetViewShape();
    const auto& mShape = mask->GetViewShape();
    if (mShape.GetDimNum() > xShape.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < mShape.GetDimNum(); ++i) {
        const int64_t ms = mShape.GetDim(i);
        const int64_t xs = xShape.GetDim(xShape.GetDimNum() - mShape.GetDimNum() + i);
        if (ms != 1 && ms != xs) {
            return false;
        }
    }
    return true;
}
} // namespace

aclnnStatus aclnnMaskedScatterV2GetWorkspaceSize(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                                 aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE(aclnnMaskedScatterV2, self, mask, updates, out);
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr, return ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = uniqueExecutor->CheckOut({self, mask, updates, out});
    OP_CHECK(ret == ACLNN_SUCCESS, return ret);

    // 入参校验（与 tiling 校验同源，尽早失败）
    OP_CHECK(mask->GetDataType() == op::DataType::DT_BOOL, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mask dtype must be bool"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(self->GetDataType() == updates->GetDataType() && self->GetDataType() == out->GetDataType(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x, updates and out must have the same dtype"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(IsBroadcastableToX(self, mask),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mask must be same-shape or right-aligned broadcastable to x"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(self->GetViewShape().GetShapeSize() <= INT32_MAX,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x too large for int32 offset domain"), return ACLNN_ERR_PARAM_INVALID);

    auto outResult = l0op::MaskedScatterV2(self, mask, updates, uniqueExecutor.get());
    OP_CHECK(outResult != nullptr, return ACLNN_ERR_PARAM_NULLPTR);
    ret = uniqueExecutor->SyncToHost();
    OP_CHECK(ret == ACLNN_SUCCESS, return ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSizeOfFirstArgsWorkspace();
    *executor = uniqueExecutor.ReleaseToACLExecutor();
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaskedScatterV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE(aclnnMaskedScatterV2, workspace, workspaceSize, executor, stream);
    // 跨核计数槽零初始化（SyncAll flags + counts）
    if (workspace != nullptr && workspaceSize > 0) {
        const uint64_t bytes = workspaceSize < kSyncWorkspaceBytes ? workspaceSize : kSyncWorkspaceBytes;
        auto rc = aclrtMemsetAsync(workspace, bytes, 0, bytes, stream);
        OP_CHECK(rc == ACL_SUCCESS, return ACLNN_ERR_RUNTIME_ERROR);
    }
    auto uniqueExecutor = CREATE_EXECUTOR();
    uniqueExecutor->ResetToACLExecutor(executor);
    return uniqueExecutor->ExecuteOp(workspaceSize, workspace, stream);
}
