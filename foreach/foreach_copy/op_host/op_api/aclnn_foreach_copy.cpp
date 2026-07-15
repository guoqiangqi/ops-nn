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
 * \file aclnn_foreach_copy.cpp
 * \brief Hand-written aclnn interface for ForeachCopy.
 *        For single tensor: directly use ViewCopy (supports both contiguous and non-contiguous output).
 *        For multiple tensors: use l0op::ForeachCopy + ViewCopy to output.
 */

#include "aclnn_foreach_copy.h"
#include "foreach_copy.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "level0/broadcast_to.h"
#include "op_api/op_api_def.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/shape_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> FOREACH_COPY_TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16,
                                                                                       DataType::DT_FLOAT,
                                                                                       DataType::DT_INT32,
                                                                                       DataType::DT_BF16,
                                                                                       DataType::DT_INT8,
                                                                                       DataType::DT_UINT8,
                                                                                       DataType::DT_INT16,
                                                                                       DataType::DT_UINT16,
                                                                                       DataType::DT_UINT32,
                                                                                       DataType::DT_DOUBLE,
                                                                                       DataType::DT_BOOL,
                                                                                       DataType::DT_INT64};

static inline bool ForeachCopyCheckNotNull(const aclTensorList *x, const aclTensorList *out) {
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static inline bool ForeachCopyCheckDtypeValid(const aclTensorList *x, const aclTensorList *out) {
    const auto& dtypeSupportList = FOREACH_COPY_TENSOR_DTYPE_SUPPORT_LIST;

    if (x->Size() == 0) {
        return true;
    }

    auto xDtype = (*x)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*x)[0], dtypeSupportList, return false);

    // check all tensors in x have the same dtype
    for (uint64_t i = 0; i < x->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*x)[i], xDtype, return false);
    }

    // check out dtype: same as x, or float<->half/bf16 cast combinations
    auto outDtype = (*out)[0]->GetDataType();
    for (uint64_t i = 0; i < out->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*out)[i], outDtype, return false);
    }

    if (xDtype == outDtype) {
        return true;
    }
    if (xDtype == DataType::DT_FLOAT && outDtype == DataType::DT_FLOAT16) {
        return true;
    } else if (xDtype == DataType::DT_FLOAT16 && outDtype == DataType::DT_FLOAT) {
        return true;
    } else if (xDtype == DataType::DT_FLOAT && outDtype == DataType::DT_BF16) {
        return true;
    } else if (xDtype == DataType::DT_BF16 && outDtype == DataType::DT_FLOAT) {
        return true;
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dtype of out must be the same as x "
            "when the dtypes of x and out are not within the supported floating-point combinations.");
        return false;
    }
}

static inline bool ForeachCopyCheckShape(const aclTensorList *x, const aclTensorList *out) {
    // tensorlist size check
    if (x->Size() != out->Size()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor lists must have the same number of tensors, got %lu and %lu",
            x->Size(), out->Size());
        return false;
    }

    // x and out shape check: out shape size must be >= x shape size
    for (uint64_t i = 0; i < x->Size(); i++) {
        if ((*x)[i]->GetViewShape().GetShapeSize() > (*out)[i]->GetViewShape().GetShapeSize()) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The shape size of %luth tensor in tensor list out should be greater "
                "than or equal to that of the tensor in the same position of the tensor list x", i);
            return false;
        }
    }
    return true;
}

static inline aclnnStatus ForeachCopyCheckParams(const aclTensorList *x, const aclTensorList *out) {
    // 1. check null pointer
    CHECK_RET(ForeachCopyCheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR);
    // 2. check tensor list size and shape before accessing tensor elements
    CHECK_RET(ForeachCopyCheckShape(x, out), ACLNN_ERR_PARAM_INVALID);
    // 3. check dtype
    CHECK_RET(ForeachCopyCheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

/*!
 * \brief 构造连续 tensorList：空 tensor 或已连续则直接用原 tensor，非空非连续则 l0op::Contiguous 转连续。
 *        保持与输入 list 索引/数量一一对应（空 tensor 不跳过，保留原 tensor），避免 kernel 端索引错位。
 *        失败返回 nullptr。
 */
static inline const aclTensorList* ForeachMakeContiguousTensorList(const aclTensorList* tensorList,
                                                                   aclOpExecutor* executor) {
    std::vector<const aclTensor*> vec;
    for (uint64_t i = 0; i < tensorList->Size(); i++) {
        auto cont = l0op::Contiguous((*tensorList)[i], executor);
        if (cont == nullptr) {
            return nullptr;
        }
        vec.push_back(cont);
    }
    return executor->AllocTensorList(vec.data(), vec.size());
}

/*!
 * \brief 将连续计算结果 ViewCopy 回写到（可能非连续的）输出 list。
 *        空 tensor 或已连续的 out 跳过（空无数据可拷；连续时 kernel 已直接写入 out 内存）。
 *        要求 contOut 与 out 索引一一对应。失败返回 false。
 */
static inline bool ForeachViewCopyToOutputTensorList(const aclTensorList* contOut, const aclTensorList* out,
                                                     aclOpExecutor* executor) {
    for (uint64_t i = 0; i < out->Size(); i++) {
        if (!(*out)[i]->IsEmpty() && !op::IsContiguous((*out)[i])) {
            if (l0op::ViewCopy((*contOut)[i], (*out)[i], executor) == nullptr) {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Log tensor metadata for diagnostics.
 *        Prints view shape, storage shape, dtype, addr, strides, and contiguous flag.
 */
static inline void LogTensorMetadata(const char* tag, const aclTensor* tensor) {
    OP_LOGW(0, "[ForeachCopy DIAG] %s: viewShape=%s, storageShape=%s, dtype=%d, addr=0x%lx, "
             "viewShapeSize=%ld, storageShapeSize=%ld, isContiguous=%d, isEmpty=%d",
             tag,
             op::ToString(tensor->GetViewShape()).GetString(),
             op::ToString(tensor->GetStorageShape()).GetString(),
             static_cast<int32_t>(tensor->GetDataType()),
             reinterpret_cast<uint64_t>(tensor->GetTensorAddr()),
             tensor->GetViewShape().GetShapeSize(),
             tensor->GetStorageShape().GetShapeSize(),
             static_cast<int32_t>(op::IsContiguous(tensor)),
             static_cast<int32_t>(tensor->IsEmpty()));
}

/**
 * @brief Process a single tensor copy: contiguous input -> ViewCopy to output.
 *        If dtype differs, Cast is applied first.
 *        ViewCopy supports both contiguous and non-contiguous output tensors.
 */
static inline bool ForeachCopySingleTensor(const aclTensor *xTensor, const aclTensor *outTensor,
                                           aclOpExecutor *executor) {
    // Diagnostic logging: print tensor metadata before processing
    LogTensorMetadata("SingleTensor input x", xTensor);
    LogTensorMetadata("SingleTensor output out", outTensor);

    // Skip empty tensors
    if (xTensor->IsEmpty() || outTensor->IsEmpty()) {
        return true;
    }

    // Make input contiguous
    auto srcContiguous = l0op::Contiguous(xTensor, executor);
    if (srcContiguous == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Contiguous failed for input tensor.");
        return false;
    }

    // If dtype differs, cast first
    auto srcCasted = srcContiguous;
    auto xDtype = xTensor->GetDataType();
    auto outDtype = outTensor->GetDataType();
    if (xDtype != outDtype) {
        srcCasted = l0op::Cast(srcContiguous, outDtype, executor);
        if (srcCasted == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Cast failed for input tensor.");
            return false;
        }
    }

    // If shape differs, broadcast to output shape
    auto srcBroadcast = srcCasted;
    if (outTensor->GetViewShape() != srcCasted->GetViewShape()) {
        auto dstTensor = executor->AllocTensor(outTensor->GetViewShape(), srcCasted->GetDataType());
        op::FVector<int64_t, op::MAX_DIM_NUM> broadcastDims = op::ToShapeVector(outTensor->GetViewShape());
        auto shapeTensor = executor->ConvertToTensor(broadcastDims.data(),
                                                      broadcastDims.size(),
                                                      static_cast<op::DataType>(ACL_INT64));
        srcBroadcast = l0op::BroadcastTo(srcCasted, dstTensor, shapeTensor, executor);
        if (srcBroadcast == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "BroadcastTo failed for input tensor.");
            return false;
        }
    }

    // ViewCopy from contiguous src to possibly non-contiguous out
    OP_LOGW(0, "[ForeachCopy DIAG] SingleTensor: calling ViewCopy, xDtype=%d, outDtype=%d",
            static_cast<int32_t>(xDtype), static_cast<int32_t>(outDtype));
    auto viewcopyResult = l0op::ViewCopy(srcBroadcast, outTensor, executor);
    if (viewcopyResult == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ViewCopy failed for output tensor.");
        return false;
    }
    return true;
}

static aclnnStatus ExecForeachCopyGetWorkspaceSize(const aclTensorList *x, aclTensorList *out,
                                                   uint64_t *workspaceSize, aclOpExecutor **executor) {
    // create OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // parameter check
    auto ret = ForeachCopyCheckParams(x, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // empty Tensorlist handling
    if (x->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Single tensor: directly use ViewCopy, no need to call l0op::ForeachCopy
    if (x->Size() == 1) {
        CHECK_RET(ForeachCopySingleTensor((*x)[0], (*out)[0], uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Multiple tensors: use l0op::ForeachCopy with contiguous buffers, then ViewCopy to output

    // Diagnostic logging: print all tensor metadata
    for (uint64_t i = 0; i < x->Size(); i++) {
        LogTensorMetadata("MultiTensor input x", (*x)[i]);
        LogTensorMetadata("MultiTensor output out", (*out)[i]);
    }

    // Input: make contiguous tensor list
    auto contiguousX = ForeachMakeContiguousTensorList(x, uniqueExecutor.get());
    CHECK_RET(contiguousX != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Output: make contiguous tensor list as kernel output buffer
    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Call l0 op ForeachCopy, output to contiguous buffer
    auto result = l0op::ForeachCopy(contiguousX, contiguousOut, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // ViewCopy from contiguous buffer to possibly non-contiguous output
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    // get workspace size
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachCopyGetWorkspaceSize(
    const aclTensorList *x,
    aclTensorList *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnForeachCopy, DFX_IN(x), DFX_OUT(out));
    return ExecForeachCopyGetWorkspaceSize(x, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachCopy(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnForeachCopy);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
