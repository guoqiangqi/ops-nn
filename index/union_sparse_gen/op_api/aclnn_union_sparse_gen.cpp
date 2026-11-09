/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_union_sparse_gen.h"

#include <algorithm>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "union_sparse_gen_l0.h"
#include "../op_host/union_sparse_gen_contract.h"

#include <limits>

using namespace op;

namespace {
constexpr int64_t kBlockX = 1;

bool CheckOptionalTensor(const aclTensor* tensor, int64_t batch)
{
    if (tensor == nullptr) {
        return true;
    }
    return tensor->GetDataType() == DataType::DT_INT32 && tensor->GetViewShape().GetDimNum() == 1 &&
           tensor->GetViewShape().GetDim(0) == batch;
}

bool CheckOutputShape(const aclTensor* output, const Shape& expected)
{
    if (output == nullptr || output->GetDataType() != DataType::DT_INT32) {
        return false;
    }
    const auto& shape = output->GetViewShape();
    if (shape.GetDimNum() != expected.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) != expected.GetDim(i)) {
            return false;
        }
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* sparseIdx, const aclTensor* sparseCount, const aclTensor* cuSqlenQ,
                        const aclTensor* cuSqlenKv, const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
                        int64_t blockX, int64_t blockY, int64_t unionSize, bool isCausal, int64_t maxUnionSparseCount,
                        int64_t numQUnionGroups, int64_t maxLogicalBlocks, aclTensor* unionSparseIdx,
                        aclTensor* unionSparseCount, aclTensor* exactMask)
{
    OP_CHECK_NULL(sparseIdx, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sparseCount, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cuSqlenQ, return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK_NULL(unionSparseIdx, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(unionSparseCount, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(exactMask, return ACLNN_ERR_PARAM_NULLPTR);

    for (const aclTensor* tensor : {sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv}) {
        if (tensor == nullptr) {
            continue;
        }
        if (tensor->GetDataType() != DataType::DT_INT32 || IsPrivateFormat(tensor->GetStorageFormat())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "UnionSparseGen inputs must be int32 ND tensors");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (sparseIdx->GetViewShape().GetDimNum() != 3 || sparseCount->GetViewShape().GetDimNum() != 2 ||
        cuSqlenQ->GetViewShape().GetDimNum() != 1 ||
        (cuSqlenKv != nullptr && cuSqlenKv->GetViewShape().GetDimNum() != 1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "UnionSparseGen input ranks are invalid");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& sparseShape = sparseIdx->GetViewShape();
    const auto& countShape = sparseCount->GetViewShape();
    const int64_t heads = sparseShape.GetDim(0);
    const int64_t batch = cuSqlenQ->GetViewShape().GetDim(0) - 1;
    if (!UnionSparseGenContract::InputFits(heads, sparseShape.GetDim(1), sparseShape.GetDim(2)) ||
        cuSqlenQ->GetViewShape().GetDim(0) > std::numeric_limits<int64_t>::max() / 4) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (countShape.GetDim(0) != heads || countShape.GetDim(1) != sparseShape.GetDim(1) ||
        (cuSqlenKv != nullptr && cuSqlenKv->GetViewShape().GetDim(0) != batch + 1) ||
        (cuSqlenKv == nullptr && seqUsedKv == nullptr) || batch < 0 || !CheckOptionalTensor(seqUsedQ, batch) ||
        !CheckOptionalTensor(seqUsedKv, batch)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "UnionSparseGen input shapes are inconsistent");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (blockX != kBlockX || (blockY != 4 && blockY != 8 && blockY != 16 && blockY != 128) ||
        (unionSize != 8 && unionSize != 16 && unionSize != 32) || !isCausal) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "unsupported UnionSparseGen attributes");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numQUnionGroups < 0 || maxLogicalBlocks <= 0 || maxUnionSparseCount <= 0 || sparseShape.GetDim(2) <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invalid UnionSparseGen scalar attributes");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maxUnionSparseCount > std::numeric_limits<int64_t>::max() / blockY) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t safeCapacity = std::min(unionSize * sparseShape.GetDim(2), maxLogicalBlocks);
    if (maxUnionSparseCount < safeCapacity) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "max_union_sparse_count=%ld is smaller than safe lower bound=%ld",
                maxUnionSparseCount, safeCapacity);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!UnionSparseGenContract::OutputFits(heads, numQUnionGroups, maxUnionSparseCount, blockY)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const Shape expectedUnion({heads, numQUnionGroups, maxUnionSparseCount});
    const Shape expectedCount({heads, numQUnionGroups});
    const Shape expectedMask({heads, numQUnionGroups, maxUnionSparseCount * blockY});
    if (!CheckOutputShape(unionSparseIdx, expectedUnion) || !CheckOutputShape(unionSparseCount, expectedCount) ||
        !CheckOutputShape(exactMask, expectedMask)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "UnionSparseGen output shape mismatch");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" {
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
    const aclTensor* sparseIdx, const aclTensor* sparseCount, const aclTensor* cuSqlenQ, const aclTensor* cuSqlenKv,
    const aclTensor* seqUsedQ, const aclTensor* seqUsedKv, int64_t blockX, int64_t blockY, int64_t unionSize,
    bool isCausal, int64_t maxQSeqlen, int64_t maxKvSeqlen, int64_t layoutSparsePattern, bool isInputIdxSorted,
    int64_t residualBlockMode, int64_t numQUnionGroups, int64_t maxLogicalBlocks, aclTensor* unionSparseIdx,
    aclTensor* unionSparseCount, aclTensor* exactMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    int64_t maxUnionSparseCount = 0;
    if (sparseIdx == nullptr || sparseIdx->GetViewShape().GetDimNum() != 3 ||
        !UnionSparseGenContract::Capacity(sparseIdx->GetViewShape().GetDim(2), unionSize, maxLogicalBlocks,
                                          residualBlockMode, maxUnionSparseCount) ||
        !UnionSparseGenContract::Attributes(maxQSeqlen, maxKvSeqlen, layoutSparsePattern)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    L2_DFX_PHASE_1(aclnnUnionSparseGen,
                   DFX_IN(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, blockX, blockY, unionSize,
                          isCausal, maxQSeqlen, maxKvSeqlen, layoutSparsePattern, isInputIdxSorted, residualBlockMode,
                          numQUnionGroups, maxLogicalBlocks),
                   DFX_OUT(unionSparseIdx, unionSparseCount, exactMask));
    auto ret = CheckParams(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, blockX, blockY, unionSize,
                           isCausal, maxUnionSparseCount, numQUnionGroups, maxLogicalBlocks, unionSparseIdx,
                           unionSparseCount, exactMask);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (numQUnionGroups == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto sparseIdxContiguous = l0op::Contiguous(sparseIdx, uniqueExecutor.get());
    auto sparseCountContiguous = l0op::Contiguous(sparseCount, uniqueExecutor.get());
    auto cuQContiguous = l0op::Contiguous(cuSqlenQ, uniqueExecutor.get());
    auto cuKvContiguous = cuSqlenKv == nullptr ? nullptr : l0op::Contiguous(cuSqlenKv, uniqueExecutor.get());
    CHECK_RET(sparseIdxContiguous != nullptr && sparseCountContiguous != nullptr && cuQContiguous != nullptr &&
                  (cuSqlenKv == nullptr || cuKvContiguous != nullptr),
              ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* seqQContiguous = seqUsedQ;
    const aclTensor* seqKvContiguous = seqUsedKv;
    if (seqQContiguous != nullptr) {
        seqQContiguous = l0op::Contiguous(seqQContiguous, uniqueExecutor.get());
        CHECK_RET(seqQContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (seqKvContiguous != nullptr) {
        seqKvContiguous = l0op::Contiguous(seqKvContiguous, uniqueExecutor.get());
        CHECK_RET(seqKvContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const auto outputs = l0op::UnionSparseGen(
        sparseIdxContiguous, sparseCountContiguous, cuQContiguous, cuKvContiguous, seqQContiguous, seqKvContiguous,
        blockX, blockY, unionSize, isCausal, maxUnionSparseCount, numQUnionGroups, maxLogicalBlocks, maxQSeqlen,
        maxKvSeqlen, layoutSparsePattern, isInputIdxSorted, residualBlockMode, uniqueExecutor.get());
    CHECK_RET(outputs[0] != nullptr && outputs[1] != nullptr && outputs[2] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(outputs[0], unionSparseIdx, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(outputs[1], unionSparseCount, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(outputs[2], exactMask, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUnionSparseGen(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnUnionSparseGen);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
}
