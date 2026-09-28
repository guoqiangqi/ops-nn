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

static const std::initializer_list<DataType> MASK_DTYPE_SUPPORT_LIST = {DataType::DT_BOOL};

static const std::initializer_list<DataType> VALUE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                         DataType::DT_BF16, DataType::DT_INT32};

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                const aclTensor* out, const uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(mask, return false);
    OP_CHECK_NULL(updates, return false);
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(workspaceSize, return false);
    OP_CHECK_NULL(executor, return false);
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                   const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(self, VALUE_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mask, MASK_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(updates, self->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    return true;
}

// mask 相对 x 的可广播性校验（与 tiling 的 AnalyzeMaskLayout 同源）
static inline bool CheckShape(const aclTensor* self, const aclTensor* mask, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(self, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(mask, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(updates, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return false);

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
    CHECK_RET(CheckShape(self, mask, out), ACLNN_ERR_PARAM_INVALID);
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
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(self, mask, updates, out, workspaceSize, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto result = l0op::MaskedScatterV2(self, mask, updates, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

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
