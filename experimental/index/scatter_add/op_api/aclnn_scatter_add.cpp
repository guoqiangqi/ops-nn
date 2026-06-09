/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_scatter_add.h"
#include "scatter_add.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/tensor_move.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t MIN_INPUT_DIM_NUM = 1;
constexpr size_t MAX_INPUT_DIM_NUM = 8;

const std::initializer_list<op::DataType> DATA_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_INT32};
const std::initializer_list<op::DataType> INDEX_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT32, op::DataType::DT_INT64};
const std::initializer_list<op::DataType> EMPTY_DTYPE_SUPPORT_LIST = {};

const std::initializer_list<op::DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910 ||
        (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
         GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E)) {
        return DATA_DTYPE_SUPPORT_LIST;
    }
    return EMPTY_DTYPE_SUPPORT_LIST;
}

int64_t NormalizeDim(int64_t dim, int64_t rank)
{
    return dim < 0 ? dim + rank : dim;
}

bool CheckNotNull(const aclTensor* self, const aclTensor* index, const aclTensor* src, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(index, return false);
    OP_CHECK_NULL(src, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

bool CheckDtypeValid(const aclTensor* self, const aclTensor* index, const aclTensor* src, const aclTensor* out)
{
    auto supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(index, INDEX_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(src, self->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    return true;
}

bool IsDim0NdSliceShape(const op::Shape& selfShape, const op::Shape& indexShape, const op::Shape& srcShape, int64_t dim)
{
    if (dim != 0 || selfShape.GetDimNum() == 0 || indexShape.GetDimNum() == 0) {
        return false;
    }
    const size_t selfRank = selfShape.GetDimNum();
    const size_t indexRank = indexShape.GetDimNum();
    const size_t srcRank = srcShape.GetDimNum();
    if (srcRank != indexRank + selfRank - 1) {
        return false;
    }
    for (size_t i = 0; i < indexRank; ++i) {
        if (srcShape.GetDim(i) != indexShape.GetDim(i)) {
            return false;
        }
    }
    for (size_t i = 1; i < selfRank; ++i) {
        if (srcShape.GetDim(indexRank + i - 1) != selfShape.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool CheckPyTorchShape(const aclTensor* self, const aclTensor* index, const aclTensor* src, const aclTensor* out,
                       int64_t dim)
{
    OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);
    auto selfShape = self->GetViewShape();
    auto indexShape = index->GetViewShape();
    auto srcShape = src->GetViewShape();

    const size_t rank = selfShape.GetDimNum();
    if (indexShape.GetDimNum() != rank || srcShape.GetDimNum() != rank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self, index and src must have same rank for scatter_add dim semantics.");
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (indexShape.GetDim(i) > srcShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "index shape must be less than or equal to src shape.");
            return false;
        }
        if (i != static_cast<size_t>(dim) && indexShape.GetDim(i) > selfShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "index shape must be less than or equal to self shape except scatter dim.");
            return false;
        }
    }
    return true;
}

bool CheckShapeForScatterAdd(const aclTensor* self, const aclTensor* index, const aclTensor* src, const aclTensor* out,
                             int64_t dim)
{
    OP_CHECK_MIN_DIM(self, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(index, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(src, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(out, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(self, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(index, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(src, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(out, MAX_INPUT_DIM_NUM, return false);

    const int64_t rank = static_cast<int64_t>(self->GetViewShape().GetDimNum());
    if (dim < -rank || dim >= rank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim must be in range [%ld, %ld].", -rank, rank - 1);
        return false;
    }
    const int64_t finalDim = NormalizeDim(dim, rank);
    if (self->GetViewShape().GetDim(finalDim) == 0 && !index->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "when self.shape[dim] = 0, index tensor must be empty.");
        return false;
    }
    if (IsDim0NdSliceShape(self->GetViewShape(), index->GetViewShape(), src->GetViewShape(), finalDim)) {
        OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);
        return true;
    }
    return CheckPyTorchShape(self, index, src, out, finalDim);
}

aclnnStatus CheckParams(const aclTensor* self, int64_t dim, const aclTensor* index, const aclTensor* src,
                        const aclTensor* out)
{
    CHECK_RET(CheckNotNull(self, index, src, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, index, src, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeForScatterAdd(self, index, src, out, dim), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

const aclTensor* PrepareScatterTarget(const aclTensor* self, aclTensor* out, aclOpExecutor* executor)
{
    auto selfContiguous = l0op::Contiguous(self, executor);
    OP_CHECK(selfContiguous != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd PrepareScatterTarget Contiguous(self) failed."),
             return nullptr);
    if (self->GetData() == out->GetData()) {
        return selfContiguous;
    }
    auto selfCopy = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
    OP_CHECK(selfCopy != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd PrepareScatterTarget AllocTensor failed."),
             return nullptr);
    auto copyResult = l0op::TensorMove(selfContiguous, selfCopy, executor);
    OP_CHECK(copyResult != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd PrepareScatterTarget TensorMove failed."),
             return nullptr);
    return selfCopy;
}
}  // namespace

aclnnStatus aclnnScatterAddGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                            const aclTensor* src, aclTensor* out, uint64_t* workspaceSize,
                                            aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnScatterAdd, DFX_IN(self, dim, index, src), DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(self, dim, index, src, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (index->IsEmpty() || self->IsEmpty()) {
        auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
        OP_CHECK(selfContiguous != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd empty path Contiguous(self) failed."),
                 return ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(selfContiguous, out, uniqueExecutor.get());
        OP_CHECK(viewCopyResult != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd empty path ViewCopy failed."),
                 return ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto target = PrepareScatterTarget(self, out, uniqueExecutor.get());
    OP_CHECK(target != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd PrepareScatterTarget failed."),
             return ACLNN_ERR_INNER_NULLPTR);
    auto indexContiguous = l0op::Contiguous(index, uniqueExecutor.get());
    OP_CHECK(indexContiguous != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd Contiguous(index) failed."),
             return ACLNN_ERR_INNER_NULLPTR);
    auto srcContiguous = l0op::Contiguous(src, uniqueExecutor.get());
    OP_CHECK(srcContiguous != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd Contiguous(src) failed."),
             return ACLNN_ERR_INNER_NULLPTR);

    const int64_t finalDim = NormalizeDim(dim, static_cast<int64_t>(self->GetViewShape().GetDimNum()));
    auto scatterAddRes = l0op::ScatterAdd(target, finalDim, indexContiguous, srcContiguous, uniqueExecutor.get());
    OP_CHECK(scatterAddRes != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd l0op::ScatterAdd failed."),
             return ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(scatterAddRes, out, uniqueExecutor.get());
    OP_CHECK(viewCopyResult != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAdd ViewCopy failed."),
             return ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
