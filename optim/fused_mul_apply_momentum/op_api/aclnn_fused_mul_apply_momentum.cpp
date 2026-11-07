/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fused_mul_apply_momentum.h"
#include "op_api/aclnn_util.h"
#include "fused_mul_apply_momentum.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/format_utils.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace op;
namespace {
constexpr int64_t MAX_INDEX = std::numeric_limits<int64_t>::max();

bool Product(const op::Shape& shape, int64_t& result)
{
    result = 1;
    bool empty = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0)
            return false;
        empty = empty || shape.GetDim(i) == 0;
    }
    if (empty) {
        result = 0;
        return true;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        if (dim != 0 && result > MAX_INDEX / dim)
            return false;
        result *= dim;
    }
    return true;
}

bool CheckView(const aclTensor* tensor, bool writable, uintptr_t& begin, uintptr_t& end)
{
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    int64_t numel = 0, storageSize = 0;
    if (!Product(shape, numel) || !Product(tensor->GetStorageShape(), storageSize))
        return false;
    if (shape.GetDimNum() != strides.size() || tensor->GetViewOffset() < 0)
        return false;
    begin = end = 0;
    if (numel == 0)
        return true;
    if (tensor->GetStorageAddr() == nullptr)
        return false;
    int64_t last = tensor->GetViewOffset();
    std::vector<std::pair<int64_t, int64_t>> ordered;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i), stride = strides[i];
        if (stride < 0 || (dim > 1 && stride > (MAX_INDEX - last) / (dim - 1)))
            return false;
        last += (dim - 1) * stride;
        if (dim > 1)
            ordered.emplace_back(stride, dim);
    }
    if (last >= storageSize)
        return false;
    if (writable) {
        std::sort(ordered.begin(), ordered.end());
        int64_t span = 1;
        for (auto [stride, dim] : ordered) {
            if (stride < span)
                return false;
            if (stride > (MAX_INDEX - span) / (dim - 1))
                return false;
            span += (dim - 1) * stride;
        }
    }
    const uintptr_t bytes = tensor->GetDataType() == DataType::DT_FLOAT ? 4 : 2;
    const uintptr_t base = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    const uintptr_t maxAddress = std::numeric_limits<uintptr_t>::max();
    if (static_cast<uint64_t>(last) >= (maxAddress - base) / bytes)
        return false;
    begin = base + static_cast<uintptr_t>(tensor->GetViewOffset()) * bytes;
    end = base + (static_cast<uintptr_t>(last) + 1) * bytes;
    return true;
}

aclnnStatus CheckParams(const std::array<const aclTensor*, 6>& inputs)
{
    for (auto tensor : inputs) {
        if (tensor == nullptr)
            return ACLNN_ERR_PARAM_NULLPTR;
    }
    auto dtype = inputs[0]->GetDataType();
    if (dtype != DataType::DT_FLOAT && dtype != DataType::DT_FLOAT16)
        return ACLNN_ERR_PARAM_INVALID;
    uintptr_t varBegin = 0, varEnd = 0, accumBegin = 0, accumEnd = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto tensor = inputs[i];
        if (tensor->GetDataType() != dtype || tensor->GetStorageFormat() != Format::FORMAT_ND ||
            tensor->GetViewFormat() != Format::FORMAT_ND)
            return ACLNN_ERR_PARAM_INVALID;
        if ((i == 1 || i == 3) && tensor->GetViewShape() != inputs[0]->GetViewShape())
            return ACLNN_ERR_PARAM_INVALID;
        int64_t count = 0;
        if (!Product(tensor->GetViewShape(), count))
            return ACLNN_ERR_PARAM_INVALID;
        if ((i == 2 || i == 4 || i == 5) && count != 1)
            return ACLNN_ERR_PARAM_INVALID;
        uintptr_t begin = 0, end = 0;
        if (!CheckView(tensor, i < 2, begin, end))
            return ACLNN_ERR_PARAM_INVALID;
        if (i == 0) {
            varBegin = begin;
            varEnd = end;
        }
        if (i == 1) {
            accumBegin = begin;
            accumEnd = end;
        }
    }
    // Conservative interval check: interleaved writable regions are not supported.
    if (varBegin < accumEnd && accumBegin < varEnd)
        return ACLNN_ERR_PARAM_INVALID;
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" {
ACLNN_API aclnnStatus aclnnFusedMulApplyMomentumGetWorkspaceSize(aclTensor* varRef, aclTensor* accumRef,
                                                                 const aclTensor* lr, const aclTensor* x1,
                                                                 const aclTensor* momentum, const aclTensor* x2,
                                                                 bool useNesterov, bool useLocking,
                                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedMulApplyMomentum, DFX_IN(varRef, accumRef, lr, x1, momentum, x2, useNesterov, useLocking),
                   DFX_OUT(varRef, accumRef));
    if (workspaceSize == nullptr || executor == nullptr)
        return ACLNN_ERR_PARAM_NULLPTR;
    *workspaceSize = 0;
    *executor = nullptr;
    std::array<const aclTensor*, 6> inputs{varRef, accumRef, lr, x1, momentum, x2};
    auto ret = CheckParams(inputs);
    if (ret != ACLNN_SUCCESS)
        return ret;
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr)
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    if (varRef->IsEmpty()) {
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    std::array<const aclTensor*, 6> dense{};
    for (size_t i = 0; i < inputs.size(); ++i) {
        dense[i] = l0op::Contiguous(inputs[i], uniqueExecutor.get());
        if (dense[i] == nullptr)
            return ACLNN_ERR_INNER_NULLPTR;
    }
    auto [varOut, accumOut] = l0op::FusedMulApplyMomentum(dense[0], dense[1], dense[2], dense[3], dense[4], dense[5],
                                                          useNesterov, useLocking, uniqueExecutor.get());
    if (varOut == nullptr || accumOut == nullptr)
        return ACLNN_ERR_INNER_NULLPTR;
    if (l0op::ViewCopy(varOut, varRef, uniqueExecutor.get()) == nullptr ||
        l0op::ViewCopy(accumOut, accumRef, uniqueExecutor.get()) == nullptr)
        return ACLNN_ERR_INNER_NULLPTR;
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

ACLNN_API aclnnStatus aclnnFusedMulApplyMomentum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                 aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedMulApplyMomentum);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
}
