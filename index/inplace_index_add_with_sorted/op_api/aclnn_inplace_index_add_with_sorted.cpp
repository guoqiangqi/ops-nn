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
#include <array>
#include <numeric>

using namespace op;

namespace {
OP_TYPE_REGISTER(InplaceIndexAddWithSorted);

bool IsDenseBase(const aclTensor* tensor)
{
    return tensor->GetStorageFormat() == Format::FORMAT_ND && IsContiguous(tensor) &&
           tensor->GetViewOffset() == 0 && tensor->GetViewShape() == tensor->GetStorageShape();
}

aclnnStatus AddSortedTask(
    aclTensor* self, const aclTensor* source, const aclTensor* sortedIndices, int64_t rows, aclOpExecutor* executor)
{
    const aclTensor* pos = nullptr;
    if (sortedIndices->GetDataType() == DataType::DT_INT64) {
        static const std::array<int64_t, 2800> identity64 = []() {
            std::array<int64_t, 2800> result{};
            std::iota(result.begin(), result.end(), int64_t{0});
            return result;
        }();
        pos = executor->ConvertToTensor(identity64.data(), rows, DataType::DT_INT64);
    } else {
        static const std::array<int32_t, 2800> identity32 = []() {
            std::array<int32_t, 2800> result{};
            std::iota(result.begin(), result.end(), int32_t{0});
            return result;
        }();
        pos = executor->ConvertToTensor(identity32.data(), rows, DataType::DT_INT32);
    }
    if (!pos) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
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
    if ((dim != 1 && dim != -2) || source->GetViewShape().GetDimNum() != 3) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto rows = source->GetViewShape().GetDim(1);
    if (rows != 64 && rows != 128 && rows != 2800) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto owner = CREATE_EXECUTOR();
    if (!owner.get()) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto status = AddSortedTask(self, source, sortedIndices, rows, owner.get());
    if (status != ACLNN_SUCCESS) {
        return status;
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
