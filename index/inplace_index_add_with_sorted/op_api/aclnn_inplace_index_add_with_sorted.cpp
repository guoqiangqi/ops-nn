/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_inplace_index_add_with_sorted.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include <limits>

using namespace op;

namespace {
OP_TYPE_REGISTER(InplaceIndexAddWithSorted);

bool IsDenseBase(const aclTensor* tensor)
{
    return tensor->GetStorageFormat() == Format::FORMAT_ND && IsContiguous(tensor) &&
           tensor->GetViewOffset() == 0 && tensor->GetViewShape() == tensor->GetStorageShape();
}

aclnnStatus AddSortedTask(
    aclTensor* self, const aclTensor* source, const aclTensor* sortedIndices, aclOpExecutor* executor)
{
    const aclTensor* pos = nullptr;    // Already sorted: position i refers to source row i.
    const aclTensor* alpha = nullptr;  // Default scale is one.
    constexpr int64_t axis = 1;
    constexpr int64_t unknownMaxGroupRows = -1;
    return ADD_TO_LAUNCHER_LIST_AICORE(
        InplaceIndexAddWithSorted, OP_INPUT(self, source, sortedIndices, pos, alpha),
        OP_OUTPUT(self), OP_ATTR(axis, unknownMaxGroupRows));
}
} // namespace

aclnnStatus aclnnInplaceIndexAddWithSortedGetWorkspaceSize(
    aclTensor* self, int64_t dim, const aclTensor* sortedIndices, const aclTensor* source,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceIndexAddWithSorted, DFX_IN(self, dim, sortedIndices, source), DFX_OUT(self));
    if (!self || !source || !sortedIndices || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto indexDtype = sortedIndices->GetDataType();
    if (self->GetDataType() != DataType::DT_FLOAT || source->GetDataType() != DataType::DT_FLOAT ||
        (indexDtype != DataType::DT_INT32 && indexDtype != DataType::DT_INT64) ||
        !IsDenseBase(self) || !IsDenseBase(source) || !IsDenseBase(sortedIndices)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Expected contiguous ND FP32 tensors and INT32 or INT64 sorted metadata");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& src = source->GetViewShape();
    const auto& dst = self->GetViewShape();
    const auto& index = sortedIndices->GetViewShape();
    constexpr int64_t width = 768;
    if ((dim != 1 && dim != -2) || src.GetDimNum() != 3 || dst.GetDimNum() != 3 ||
        src.GetDim(0) != 1 || dst.GetDim(0) != 1 || src.GetDim(2) != width || dst.GetDim(2) != width ||
        index.GetDimNum() != 1 || index.GetDim(0) != src.GetDim(1)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t rows = src.GetDim(1);
    const int64_t groups = dst.GetDim(1);
    constexpr int64_t maxRows = std::numeric_limits<int32_t>::max();
    if (rows < 0 || groups < 0 || rows > maxRows || groups > maxRows || (groups == 0 && rows != 0)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto owner = CREATE_EXECUTOR();
    if (!owner.get()) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (rows != 0) {
        const auto status = AddSortedTask(self, source, sortedIndices, owner.get());
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    *workspaceSize = owner.get()->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInplaceIndexAddWithSorted(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceIndexAddWithSorted);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
