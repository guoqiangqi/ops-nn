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
#include "../op_host/union_sparse_gen_dfx.h"
#include "log/log.h"
#include "opdev/data_type_utils.h"

#include <limits>

using namespace op;

namespace {
using namespace UnionSparseGenDfx;
constexpr const char* kOpName = "UnionSparseGen";

aclnnStatus CheckTensor(const aclTensor* tensor, const char* name, size_t rank, bool optional = false,
                        DataType dtype = DataType::DT_INT32)
{
    if (tensor == nullptr) {
        if (optional) {
            return ACLNN_SUCCESS;
        }
        OP_LOGE_WITH_INVALID_INPUT(kOpName, name);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (tensor->GetDataType() != dtype) {
        OP_LOGE_FOR_INVALID_DTYPE(kOpName, name, op::ToString(tensor->GetDataType()).GetString(),
                                  op::ToString(dtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (IsPrivateFormat(tensor->GetStorageFormat())) {
        OP_LOGE_FOR_INVALID_FORMAT(kOpName, name, op::ToString(tensor->GetStorageFormat()).GetString(),
                                   "public dense format (ND/NCL and other public formats)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (tensor->GetViewShape().GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(kOpName, name, std::to_string(tensor->GetViewShape().GetDimNum()),
                                     std::to_string(rank));
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(const aclTensor* sparseBlockIdx, const aclTensor* sparseBlockCount, const aclTensor* cuSqlenQ,
                        const aclTensor* cuSqlenKv, const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
                        const aclIntArray* blockShape, int64_t unionSize, int64_t maskType, int64_t maxQSeqlen,
                        int64_t maxKvSeqlen, int64_t layout, int64_t residual, int64_t groups, int64_t logical,
                        bool sorted, int64_t& capacity, aclTensor* unionIdx, aclTensor* unionCount, aclTensor* mask)
{
    if (blockShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "blockShape");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!UnionSparseGenContract::SupportsBlockShape(blockShape->GetData(), blockShape->Size())) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "blockShape", "expected two elements [1,128]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t blockY = blockShape->GetData()[1];
    const aclTensor* inputs[] = {sparseBlockIdx, sparseBlockCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv};
    constexpr size_t ranks[] = {3, 2, 1, 1, 1, 1};
    for (size_t i = 0; i < 6; ++i) {
        const auto status = CheckTensor(inputs[i], kInputNames[i], ranks[i], i >= 2,
                                        (i == 2 || i == 3) ? DataType::DT_INT64 : DataType::DT_INT32);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    if (cuSqlenQ == nullptr && seqUsedQ == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "cuSqlenQ,seqUsedQ,seqUsedKv",
                                                 "fixed Q slots require seqUsedQ when cuSqlenQ is null");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cuSqlenKv == nullptr && seqUsedKv == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "cuSqlenKv,seqUsedKv",
                                                 "both are null; provide cuSqlenKv or seqUsedKv");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& sd = sparseBlockIdx->GetViewShape();
    if (!UnionSparseGenContract::InputFits(sd.GetDim(0), sd.GetDim(1), sd.GetDim(2))) {
        OP_LOGE_FOR_INVALID_SHAPE(kOpName, "sparseBlockIdx", ShapeText(sd),
                                  "nonnegative [H,T,K] with int32 byte extent <= INT64_MAX");
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t batch = 0;
    if (!UnionSparseGenContract::LengthGeometry(sd.GetDim(1), cuSqlenQ ? cuSqlenQ->GetViewShape().GetDim(0) : -1,
                                                seqUsedQ ? seqUsedQ->GetViewShape().GetDim(0) : -1, maxQSeqlen,
                                                maxKvSeqlen, batch)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "cuSqlenQ,seqUsedQ,T",
            "prefix requires [B+1]; fixed Q requires maxQ>0 and T=B*maxQ; max attrs must be >=-1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const Shape countShape({sd.GetDim(0), sd.GetDim(1)});
    if (sparseBlockCount->GetViewShape() != countShape) {
        OP_LOGE_FOR_INVALID_SHAPE(kOpName, "sparseBlockCount", ShapeText(sparseBlockCount->GetViewShape()),
                                  ShapeText(countShape));
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (size_t i = 3; i < 6; ++i) {
        const int64_t expected = i == 3 ? batch + 1 : batch;
        if (inputs[i] != nullptr && inputs[i]->GetViewShape().GetDim(0) != expected) {
            OP_LOGE_FOR_INVALID_SHAPE(kOpName, kInputNames[i], ShapeText(inputs[i]->GetViewShape()),
                                      "[" + std::to_string(expected) + "]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const bool valid[] = {unionSize == 8,
                          UnionSparseGenContract::SupportsMask(maskType),
                          layout == 4,
                          residual == 0,
                          sorted,
                          groups >= 0 && (batch != 0 || groups == 0),
                          logical > 0 && logical <= std::numeric_limits<int32_t>::max(),
                          sd.GetDim(2) > 0};
    const char* names[] = {"unionSize",        "maskType",       "layoutSparsePattern", "residualBlockMode",
                           "isInputIdxSorted", "totalqUnionNum", "maxLogicalBlocks",    "K"};
    const int64_t values[] = {unionSize, maskType, layout, residual, sorted, groups, logical, sd.GetDim(2)};
    const char* expected[] = {"8", "0 (noncausal) or 1 (causal)", "4", "0", "true", ">= 0", "[1,INT32_MAX]", "> 0"};
    for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); ++i) {
        if (!valid[i]) {
            OP_LOGE_FOR_INVALID_VALUE(kOpName, names[i], std::to_string(values[i]), expected[i]);
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (!UnionSparseGenContract::Capacity(sd.GetDim(2), unionSize, logical, residual, capacity)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "K,unionSize,residualBlockMode",
            "K=" + std::to_string(sd.GetDim(2)) + ", unionSize=" + std::to_string(unionSize) +
                ", residualBlockMode=" + std::to_string(residual) + "; unionSize*(K+residualBlockMode) must fit int64");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (capacity > std::numeric_limits<int64_t>::max() / blockY ||
        !UnionSparseGenContract::OutputFits(sd.GetDim(0), groups, capacity, blockY)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "output geometry",
            "H=" + std::to_string(sd.GetDim(0)) + ", G=" + std::to_string(groups) + ", U=" + std::to_string(capacity) +
                ", blockY=" + std::to_string(blockY) + "; all int32 output byte extents and dimensions must fit int64");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const aclTensor* outputs[] = {unionIdx, unionCount, mask};
    const char* outputNames[] = {"unionSparseIdx", "unionSparseCount", "exactMask"};
    const Shape shapes[] = {Shape({sd.GetDim(0), groups, capacity}), Shape({sd.GetDim(0), groups}),
                            Shape({sd.GetDim(0), groups, capacity * blockY})};
    for (size_t i = 0; i < 3; ++i) {
        const auto status = CheckTensor(outputs[i], outputNames[i], i == 1 ? 2 : 3);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
        if (outputs[i]->GetViewShape() != shapes[i]) {
            OP_LOGE_FOR_INVALID_SHAPE(kOpName, outputNames[i], ShapeText(outputs[i]->GetViewShape()),
                                      ShapeText(shapes[i]));
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" {
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(const aclTensor* sparseBlockIdx, const aclTensor* sparseBlockCount,
                                                const aclTensor* cuSqlenQOptional, const aclTensor* cuSqlenKvOptional,
                                                const aclTensor* seqUsedQOptional, const aclTensor* seqUsedKvOptional,
                                                const aclIntArray* blockShape, int64_t unionSize, int64_t maskType,
                                                int64_t maxQSeqlen, int64_t maxKvSeqlen, int64_t layoutSparsePattern,
                                                bool isInputIdxSorted, int64_t residualBlockMode,
                                                int64_t totalqUnionNum, int64_t maxLogicalBlocks,
                                                aclTensor* unionSparseIdx, aclTensor* unionSparseCount,
                                                aclTensor* exactMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, workspaceSize == nullptr ? "workspaceSize" : "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    int64_t maxUnionSparseCount = 0;
    L2_DFX_PHASE_1(aclnnUnionSparseGen,
                   DFX_IN(sparseBlockIdx, sparseBlockCount, cuSqlenQOptional, cuSqlenKvOptional, seqUsedQOptional,
                          seqUsedKvOptional, blockShape, unionSize, maskType, maxQSeqlen, maxKvSeqlen,
                          layoutSparsePattern, isInputIdxSorted, residualBlockMode, totalqUnionNum, maxLogicalBlocks),
                   DFX_OUT(unionSparseIdx, unionSparseCount, exactMask));
    const auto ret = CheckParams(sparseBlockIdx, sparseBlockCount, cuSqlenQOptional, cuSqlenKvOptional,
                                 seqUsedQOptional, seqUsedKvOptional, blockShape, unionSize, maskType, maxQSeqlen,
                                 maxKvSeqlen, layoutSparsePattern, residualBlockMode, totalqUnionNum, maxLogicalBlocks,
                                 isInputIdxSorted, maxUnionSparseCount, unionSparseIdx, unionSparseCount, exactMask);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (totalqUnionNum == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto sparseIdxContiguous = l0op::Contiguous(sparseBlockIdx, uniqueExecutor.get());
    auto sparseCountContiguous = l0op::Contiguous(sparseBlockCount, uniqueExecutor.get());
    auto cuQContiguous = cuSqlenQOptional == nullptr ? nullptr :
                                                       l0op::Contiguous(cuSqlenQOptional, uniqueExecutor.get());
    auto cuKvContiguous = cuSqlenKvOptional == nullptr ? nullptr :
                                                         l0op::Contiguous(cuSqlenKvOptional, uniqueExecutor.get());
    CHECK_RET(sparseIdxContiguous != nullptr && sparseCountContiguous != nullptr &&
                  (cuSqlenQOptional == nullptr || cuQContiguous != nullptr) &&
                  (cuSqlenKvOptional == nullptr || cuKvContiguous != nullptr),
              ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* seqQContiguous = seqUsedQOptional;
    const aclTensor* seqKvContiguous = seqUsedKvOptional;
    if (seqQContiguous != nullptr) {
        seqQContiguous = l0op::Contiguous(seqQContiguous, uniqueExecutor.get());
        CHECK_RET(seqQContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (seqKvContiguous != nullptr) {
        seqKvContiguous = l0op::Contiguous(seqKvContiguous, uniqueExecutor.get());
        CHECK_RET(seqKvContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    aclnnStatus launchStatus = ACLNN_SUCCESS;
    const auto outputs = l0op::UnionSparseGen(
        sparseIdxContiguous, sparseCountContiguous, cuQContiguous, cuKvContiguous, seqQContiguous, seqKvContiguous,
        blockShape, unionSize, maskType, maxUnionSparseCount, totalqUnionNum, maxLogicalBlocks, maxQSeqlen, maxKvSeqlen,
        layoutSparsePattern, isInputIdxSorted, residualBlockMode, uniqueExecutor.get(), launchStatus);
    if (launchStatus != ACLNN_SUCCESS) {
        return launchStatus;
    }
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
