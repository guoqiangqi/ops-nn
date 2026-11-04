/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ADD_RMS_NORM_QUANT_EMPTY_H_
#define ADD_RMS_NORM_QUANT_EMPTY_H_

#include <initializer_list>
#include <limits>
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/shape_utils.h"

// Used only by the regbase L2 empty path, before any computation is scheduled.
namespace AddRmsNormQuantEmpty {
inline bool HasEmptyTensor(std::initializer_list<const aclTensor*> tensors)
{
    for (const auto* tensor : tensors) {
        if (tensor != nullptr && tensor->IsEmpty()) {
            return true;
        }
    }
    return false;
}

inline bool CheckShapeDims(std::initializer_list<const aclTensor*> tensors)
{
    for (const auto* tensor : tensors) {
        if (tensor != nullptr) {
            OP_CHECK_MIN_DIM(tensor, 1, return false);
            OP_CHECK_MAX_DIM(tensor, op::MAX_SUPPORT_DIMS_NUMS, return false);
            CHECK_RET(CheckDims(tensor), false);
            const auto& shape = tensor->GetViewShape();
            for (size_t i = 0; i < shape.GetDimNum(); ++i) {
                OP_CHECK(shape.GetDim(i) >= 0,
                         OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor shape %s must contain only nonnegative dimensions.",
                                 op::ToString(shape).GetString()),
                         return false);
            }
        }
    }
    return true;
}

inline bool CheckSameShape(const aclTensor* reference, std::initializer_list<const aclTensor*> tensors)
{
    for (const auto* tensor : tensors) {
        if (tensor != nullptr) {
            OP_CHECK_SHAPE_NOT_EQUAL(reference, tensor, return false);
        }
    }
    return true;
}

inline op::Shape NormShape(const aclTensor* tensor, bool allowLeadingSingleton)
{
    const auto& shape = tensor->GetViewShape();
    if (allowLeadingSingleton && shape.GetDimNum() == 2 && shape.GetDim(0) == 1) {
        return op::Shape({shape.GetDim(1)});
    }
    return shape;
}

inline bool GetShapeSize(const op::Shape& shape, int64_t& size)
{
    size = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) == 0) {
            size = 0;
            return true;
        }
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        OP_CHECK(size <= std::numeric_limits<int64_t>::max() / shape.GetDim(i),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor shape %s has a size exceeding INT64_MAX.",
                         op::ToString(shape).GetString()),
                 return false);
        size *= shape.GetDim(i);
    }
    return true;
}

inline bool CheckNormQuantShape(const aclTensor* x1, const aclTensor* gamma, const aclTensor* beta,
                                const aclTensor* scales1, const aclTensor* scales2, const aclTensor* zeroPoints1,
                                const aclTensor* zeroPoints2, bool allowLeadingSingleton = false)
{
    const auto& xShape = x1->GetViewShape();
    const auto gammaShape = NormShape(gamma, allowLeadingSingleton);
    const auto& scaleShape = scales1->GetViewShape();
    const auto gammaRank = gammaShape.GetDimNum();
    OP_CHECK(gammaRank <= xShape.GetDimNum(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma shape %s must not have a higher rank than x1 shape %s.",
                     op::ToString(gammaShape).GetString(), op::ToString(xShape).GetString()),
             return false);
    for (size_t i = 0; i < gammaRank; ++i) {
        OP_CHECK(gammaShape.GetDim(i) == xShape.GetDim(xShape.GetDimNum() - gammaRank + i),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma shape %s must match the normalized suffix of x1 shape %s.",
                         op::ToString(gammaShape).GetString(), op::ToString(xShape).GetString()),
                 return false);
    }
    if (beta != nullptr) {
        OP_CHECK(NormShape(beta, allowLeadingSingleton) == gammaShape,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta shape %s must have the same normalized shape as gamma %s.",
                         op::ToString(beta->GetViewShape()).GetString(), op::ToString(gammaShape).GetString()),
                 return false);
    }
    int64_t gammaSize = 0;
    int64_t scaleSize = 0;
    CHECK_RET(GetShapeSize(gammaShape, gammaSize) && GetShapeSize(scaleShape, scaleSize), false);
    // Match the regbase tiling contract, including quantization parameters with
    // different ranks but the same element count and last dimension.
    OP_CHECK(
        gammaSize == scaleSize && gammaShape.GetDim(gammaRank - 1) == scaleShape.GetDim(scaleShape.GetDimNum() - 1),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scales1 shape %s must match gamma shape %s in size and last dimension.",
                op::ToString(scaleShape).GetString(), op::ToString(gammaShape).GetString()),
        return false);
    return CheckSameShape(scales1, {scales2, zeroPoints1, zeroPoints2});
}
} // namespace AddRmsNormQuantEmpty

#endif // ADD_RMS_NORM_QUANT_EMPTY_H_
