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
 */
#include "aclnn_masked_scatter_v2.h"
#include "masked_scatter_v2.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace {
constexpr size_t MAX_DIM_LEN = 8;

static const std::initializer_list<DataType> VALUE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                         DataType::DT_BF16, DataType::DT_INT32};

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                const aclTensor* out, const uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (self == nullptr || mask == nullptr || updates == nullptr || out == nullptr || workspaceSize == nullptr ||
        executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "input pointer is null.");
        return false;
    }
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                   const aclTensor* out)
{
    bool selfSupported = false;
    for (auto t : VALUE_DTYPE_SUPPORT_LIST) {
        if (self->GetDataType() == t) {
            selfSupported = true;
        }
    }
    if (!selfSupported || mask->GetDataType() != op::DataType::DT_BOOL) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self dtype not supported or mask dtype is not bool.");
        return false;
    }
    if (updates->GetDataType() != self->GetDataType() || out->GetDataType() != self->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x, updates and out must have the same dtype.");
        return false;
    }
    return true;
}

// mask 相对 x 的可广播性校验（与 tiling 的 AnalyzeMaskLayout 同源）
static inline bool CheckShape(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                              const aclTensor* out)
{
    if (self->GetViewShape().GetDimNum() > MAX_DIM_LEN || mask->GetViewShape().GetDimNum() > MAX_DIM_LEN ||
        updates->GetViewShape().GetDimNum() > MAX_DIM_LEN || out->GetViewShape().GetDimNum() > MAX_DIM_LEN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "tensor rank must not exceed %zu.", MAX_DIM_LEN);
        return false;
    }

    auto xShape = self->GetViewShape();
    auto mShape = mask->GetViewShape();
    if (mShape.GetDimNum() > xShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mask rank must not exceed x rank.");
        return false;
    }
    for (size_t i = 0; i < mShape.GetDimNum(); ++i) {
        const int64_t ms = mShape.GetDim(i);
        const int64_t xs = xShape.GetDim(xShape.GetDimNum() - mShape.GetDimNum() + i);
        if (ms != 1 && ms != xs) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mask dim %zu is not broadcastable to x.", i);
            return false;
        }
    }
    if (out->GetViewShape() != xShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out shape must equal x shape.");
        return false;
    }
    if (xShape.GetShapeSize() > INT32_MAX) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x too large for int32 offset domain.");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                               const aclTensor* out, const uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_RET(CheckNotNull(self, mask, updates, out, workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, mask, updates, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, mask, updates, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMaskedScatterV2GetWorkspaceSize(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                                 aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMaskedScatterV2, DFX_IN(self, mask, updates), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    auto ret = CheckParams(self, mask, updates, out, workspaceSize, executor);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    auto result = l0op::MaskedScatterV2(self, mask, updates, uniqueExecutor.get());
    if (result == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaskedScatterV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMaskedScatterV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
