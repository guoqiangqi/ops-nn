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
 * \file foreach_null_check_helper.h
 * \brief Common null-entry checks for foreach op_api TensorList parameters
 */

#ifndef FOREACH_NULL_CHECK_HELPER_H
#define FOREACH_NULL_CHECK_HELPER_H

#include <cstdint>

#include "opdev/op_log.h"
#include "opdev/common_types.h"

namespace op {

namespace detail {
// Defensive upper bound: reject shapes whose element count cannot be represented after multiplying by the
// largest element size (8 bytes, i.e. double), which prevents numel x elementSize overflow in downstream code.
constexpr int64_t MAX_TENSOR_SHAPE_SIZE = INT64_MAX / 8;

// Shape::GetShapeSize() detects multiplication overflow and returns a negative sentinel (kInvalidDimValue),
// so both the negative case and the over-large positive case are rejected here.
inline bool CheckOneTensorShapeSize(const aclTensor* tensor, const char* name, uint64_t index)
{
    const int64_t viewShapeSize = tensor->GetViewShape().GetShapeSize();
    if (viewShapeSize < 0 || viewShapeSize > MAX_TENSOR_SHAPE_SIZE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s[%lu] view shape size %ld exceeds representable range.", name, index,
                (long)viewShapeSize);
        return false;
    }
    // Some call paths may only carry a view shape; an empty/absent storage shape has shape size 1 and passes.
    // When storage shape is present (tiling consumes GetStorageShape()), validate it with the same bound.
    const int64_t storageShapeSize = tensor->GetStorageShape().GetShapeSize();
    if (storageShapeSize < 0 || storageShapeSize > MAX_TENSOR_SHAPE_SIZE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s[%lu] storage shape size %ld exceeds representable range.", name, index,
                (long)storageShapeSize);
        return false;
    }
    return true;
}
} // namespace detail

/* 检查 TensorList 中每个 aclTensor 指针非空且 view/storage shape size 可表示,
   避免 CheckDtype/CheckShape/CheckFormat 解引用空指针及 numel×elementSize 溢出导致 SIGSEGV */
inline bool CheckTensorListNotNull(const aclTensorList* tensorList, const char* name)
{
    for (uint64_t i = 0; i < tensorList->Size(); i++) {
        if ((*tensorList)[i] == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s[%lu] is null.", name, i);
            return false;
        }
        if (!detail::CheckOneTensorShapeSize((*tensorList)[i], name, i)) {
            return false;
        }
    }
    return true;
}

} // namespace op

#endif // FOREACH_NULL_CHECK_HELPER_H
