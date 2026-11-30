/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_inplace_sorted_segment_sum.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "../op_host/sorted_segment_sum_shape.h"

using namespace op;

namespace {
OP_TYPE_REGISTER(InplaceSortedSegmentSum);

bool IsDenseBase(const aclTensor* tensor)
{
    return tensor->GetStorageFormat() == Format::FORMAT_ND && IsContiguous(tensor) && tensor->GetViewOffset() == 0 &&
           tensor->GetViewShape() == tensor->GetStorageShape();
}

aclnnStatus AddSortedTask(aclTensor* self, const aclTensor* source, const aclTensor* sortedIndices,
                          aclOpExecutor* executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(InplaceSortedSegmentSum, OP_INPUT(self, source, sortedIndices), OP_OUTPUT(self));
}
} // namespace

aclnnStatus aclnnInplaceSortedSegmentSumGetWorkspaceSize(aclTensor* self, const aclTensor* source,
                                                         const aclTensor* sortedIndices, uint64_t* workspaceSize,
                                                         aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceSortedSegmentSum, DFX_IN(self, source, sortedIndices), DFX_OUT(self));
    if (!self || !source || !sortedIndices || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto dtype = self->GetDataType();
    const auto indexDtype = sortedIndices->GetDataType();
    if ((dtype != DataType::DT_FLOAT && dtype != DataType::DT_FLOAT16 && dtype != DataType::DT_BF16) ||
        source->GetDataType() != dtype || (indexDtype != DataType::DT_INT32 && indexDtype != DataType::DT_INT64) ||
        !IsDenseBase(self) || !IsDenseBase(source) || !IsDenseBase(sortedIndices)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Expected matching contiguous ND FP32, FP16 or BF16 tensors and INT32 or INT64 sorted metadata");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& src = source->GetViewShape();
    const auto& dst = self->GetViewShape();
    const auto& index = sortedIndices->GetViewShape();
    if (!Ops::NN::IsSortedSegmentSumShape(dst, src, index)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto owner = CREATE_EXECUTOR();
    if (!owner.get()) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (src.GetDim(0) != 0 && src.GetDim(1) != 0 && src.GetDim(2) != 0) {
        const auto status = AddSortedTask(self, source, sortedIndices, owner.get());
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    *workspaceSize = owner.get()->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInplaceSortedSegmentSum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceSortedSegmentSum);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
