/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_EMPTY_H
#define ADD_RMS_NORM_DYNAMIC_QUANT_EMPTY_H

#include <array>
#include <limits>
#include "aclnn_kernels/common/op_error_check.h"
#include "log/log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "add_rms_norm_dynamic_quant.h"

// These helpers are called only from the regbase empty-tensor paths after pointer and rank checks.
namespace AddRmsNormDynamicQuantEmpty {
struct Outputs {
    aclTensor* y1;
    aclTensor* y2;
    aclTensor* x;
    aclTensor* scale1;
    aclTensor* scale2;
    bool processOut1;
    bool processOut2;
};

inline bool InvalidShape(const aclTensor* tensor, const char* name, const char* reason)
{
    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("AddRmsNormDynamicQuant", name,
                                          op::ToString(tensor->GetViewShape()).GetString(), reason);
    return false;
}

inline bool CheckSameShape(const aclTensor* tensor, const op::Shape& expected, const char* name)
{
    if (tensor->GetViewShape() != expected) {
        OP_LOGE_FOR_INVALID_SHAPE("AddRmsNormDynamicQuant", name, op::ToString(tensor->GetViewShape()).GetString(),
                                  op::ToString(expected).GetString());
        return false;
    }
    return true;
}

inline bool CheckInputs(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smooth1,
                        const aclTensor* smooth2, const aclTensor* beta)
{
    const auto& shape = x1->GetViewShape();
    const op::Shape gammaShape({shape.GetDim(shape.GetDimNum() - 1)});
    return CheckSameShape(x2, shape, "x2") && CheckSameShape(gamma, gammaShape, "gamma") &&
           (smooth1 == nullptr || CheckSameShape(smooth1, gammaShape, "smoothScale1Optional")) &&
           (smooth2 == nullptr || CheckSameShape(smooth2, gammaShape, "smoothScale2Optional")) &&
           (beta == nullptr || CheckSameShape(beta, gammaShape, "betaOptional"));
}

inline bool GetRowShape(const aclTensor* x1, op::Shape& prefix, int64_t& rows)
{
    const auto& shape = x1->GetViewShape();
    rows = 1;
    // Detect a zero before multiplication, including a zero after a large prefix.
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return InvalidShape(x1, "x1", "Dimensions must be nonnegative.");
        }
        if (i + 1 < shape.GetDimNum()) {
            prefix.AppendDim(shape.GetDim(i));
            if (shape.GetDim(i) == 0) {
                rows = 0;
            }
        }
    }
    for (size_t i = 0; i < prefix.GetDimNum() && rows != 0; ++i) {
        if (rows > std::numeric_limits<int64_t>::max() / prefix.GetDim(i)) {
            return InvalidShape(x1, "x1", "The number of rows exceeds INT64_MAX.");
        }
        rows *= prefix.GetDim(i);
    }
    return true;
}

inline bool CheckScale(const aclTensor* scale, const op::Shape& prefix, int64_t rows, const char* name)
{
    auto keepDim = prefix;
    keepDim.AppendDim(1);
    const auto& shape = scale->GetViewShape();
    if (shape != prefix && shape != op::Shape({rows}) && shape != keepDim) {
        return InvalidShape(scale, name,
                            "Expected the x1 prefix shape, its flattened shape, or a trailing dimension of 1.");
    }
    return true;
}

inline bool CheckQuantized(const aclTensor* y, const op::Shape& inputShape, int64_t rows, bool allowFlatten,
                           const char* name)
{
    auto expected = inputShape;
    const auto last = inputShape.GetDimNum() - 1;
    const auto cols = inputShape.GetDim(last);
    if (y->GetDataType() == op::DataType::DT_INT32) {
        constexpr int64_t INT4_PER_INT32 = 8;
        if (cols % INT4_PER_INT32 != 0) {
            return InvalidShape(y, name, "Packed INT4 requires the x1 last dimension to be divisible by 8.");
        }
        expected.SetDim(last, cols / INT4_PER_INT32);
    } else if (y->GetDataType() == op::DataType::DT_INT4 && cols % 2 != 0) {
        return InvalidShape(y, name, "INT4 requires an even x1 last dimension.");
    }
    if (allowFlatten && y->GetViewShape() == op::Shape({rows, cols})) {
        return true;
    }
    return CheckSameShape(y, expected, name);
}

inline bool CheckOutputs(const aclTensor* x1, const Outputs& out, bool allowFlatten)
{
    op::Shape prefix;
    int64_t rows = 0;
    return GetRowShape(x1, prefix, rows) && CheckSameShape(out.x, x1->GetViewShape(), "xOut") &&
           (!out.processOut1 || (CheckQuantized(out.y1, x1->GetViewShape(), rows, allowFlatten, "y1Out") &&
                                 CheckScale(out.scale1, prefix, rows, "scale1Out"))) &&
           (!out.processOut2 || (CheckQuantized(out.y2, x1->GetViewShape(), rows, allowFlatten, "y2Out") &&
                                 CheckScale(out.scale2, prefix, rows, "scale2Out")));
}

inline bool AllOutputsEmpty(const Outputs& out)
{
    return out.x->IsEmpty() && (!out.processOut1 || (out.y1->IsEmpty() && out.scale1->IsEmpty())) &&
           (!out.processOut2 || (out.y2->IsEmpty() && out.scale2->IsEmpty()));
}

inline aclnnStatus Compute(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* smooth1,
                           const aclTensor* smooth2, const aclTensor* beta, double epsilon,
                           const aclBoolArray* outputMask, const Outputs& out, aclOpExecutor* executor)
{
    auto dtype = (out.processOut1 ? out.y1 : out.y2)->GetDataType();
    if (dtype == op::DataType::DT_INT32) {
        dtype = op::DataType::DT_INT4;
    }
    // All present inputs are empty. Use zero-size metadata so tiling sees their view shapes,
    // even when the caller's backing storage is nonempty. No input data needs to be copied.
    std::array<const aclTensor*, 6> inputs{x1, x2, gamma, smooth1, smooth2, beta};
    for (auto& tensor : inputs) {
        if (tensor != nullptr) {
            tensor = executor->AllocTensor(tensor->GetViewShape(), tensor->GetDataType(), op::Format::FORMAT_ND);
            CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    const auto result = l0op::AddRmsNormDynamicQuant(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
                                                     epsilon, outputMask, static_cast<int>(dtype), out.x, out.scale1,
                                                     out.scale2, executor);
    for (auto tensor : result) {
        CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (out.processOut1) {
        CHECK_RET(l0op::ViewCopy(result[3], out.scale1, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (out.processOut2) {
        CHECK_RET(l0op::ViewCopy(result[4], out.scale2, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    return ACLNN_SUCCESS;
}
} // namespace AddRmsNormDynamicQuantEmpty
#endif // ADD_RMS_NORM_DYNAMIC_QUANT_EMPTY_H
