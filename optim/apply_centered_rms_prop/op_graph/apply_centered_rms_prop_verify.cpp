/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "apply_centered_rms_prop_proto.h"
#include "log/log.h"

namespace ge {
namespace {
constexpr const char* INPUT_NAMES[] = {"var", "mg", "ms", "mom", "lr", "rho", "momentum", "epsilon", "grad"};
constexpr size_t MAX_RANK = 8;

bool IsUnknownRank(const std::vector<int64_t>& dims)
{
    return dims.size() == 1 && dims[0] == -2;
}

bool ShapesCompatible(const std::vector<int64_t>& lhs, const std::vector<int64_t>& rhs)
{
    if (IsUnknownRank(lhs) || IsUnknownRank(rhs)) {
        return true;
    }
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i] >= 0 && rhs[i] >= 0 && lhs[i] != rhs[i]) {
            return false;
        }
    }
    return true;
}
} // namespace

graphStatus VerifyApplyCenteredRMSProp(op::ApplyCenteredRMSProp op)
{
    const auto varDtype = op.GetInputDescByName("var").GetDataType();
    const auto varDims = op.GetInputDescByName("var").GetShape().GetDims();
    for (size_t i = 0; i < sizeof(INPUT_NAMES) / sizeof(INPUT_NAMES[0]); ++i) {
        const auto desc = op.GetInputDescByName(INPUT_NAMES[i]);
        const auto dtype = desc.GetDataType();
        if (dtype != DT_FLOAT && dtype != DT_FLOAT16 && dtype != DT_BF16) {
            OP_LOGE("ApplyCenteredRMSProp", "Input %s dtype must be float32, float16 or bfloat16, got %d.",
                    INPUT_NAMES[i], static_cast<int>(dtype));
            return GRAPH_FAILED;
        }
        if (dtype != varDtype) {
            OP_LOGE("ApplyCenteredRMSProp", "Input %s dtype must match var dtype (got %d, expected %d).",
                    INPUT_NAMES[i], static_cast<int>(dtype), static_cast<int>(varDtype));
            return GRAPH_FAILED;
        }
        // Validate both descriptors before GE can normalize a public format to ND.
        if (desc.GetFormat() != FORMAT_ND || desc.GetOriginFormat() != FORMAT_ND) {
            OP_LOGE("ApplyCenteredRMSProp", "Input %s must use ND format (format=%d, origin_format=%d).",
                    INPUT_NAMES[i], static_cast<int>(desc.GetFormat()), static_cast<int>(desc.GetOriginFormat()));
            return GRAPH_FAILED;
        }
        const auto dims = desc.GetShape().GetDims();
        if (dims.size() > MAX_RANK) {
            OP_LOGE("ApplyCenteredRMSProp", "Input %s rank must not exceed 8.", INPUT_NAMES[i]);
            return GRAPH_FAILED;
        }
        if (i >= 4 && i <= 7) {
            // A scalar is represented as either {} or {1}; defer unknown dimensions to tiling.
            if (!IsUnknownRank(dims) &&
                (dims.size() > 1 || (dims.size() == 1 && dims[0] >= 0 && dims[0] != 1))) {
                OP_LOGE("ApplyCenteredRMSProp", "Input %s must be a scalar with one element.", INPUT_NAMES[i]);
                return GRAPH_FAILED;
            }
        } else if (!ShapesCompatible(varDims, dims)) {
            OP_LOGE("ApplyCenteredRMSProp", "Input %s shape must match var shape.", INPUT_NAMES[i]);
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

VERIFY_FUNC_REG(ApplyCenteredRMSProp, VerifyApplyCenteredRMSProp);
} // namespace ge
