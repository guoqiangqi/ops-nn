/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "inplace_cross_entropy_sum_exp_and_index_logit.h"
#include "aclnn_inplace_cross_entropy_sum_exp_and_index_logit.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

constexpr int64_t PARAM_MIN_DIM_NUM = 2;
constexpr int64_t PARAM_MAX_DIM_NUM = 3;
constexpr int64_t PARAM_MIN_V_LOCAL = 16;
constexpr int64_t PARAM_MAX_V_LOCAL = 204800;
constexpr int64_t PARAM_MAX_N = 32768;
constexpr int64_t PARAM_ALIGN_BF16 = 16;
constexpr int64_t PARAM_ALIGN_FP32 = 8;
constexpr int64_t PARAM_DIM_3D = 3;

int64_t ShapeElementCount(const op::Shape& shape)
{
    int64_t num = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        num *= shape.GetDim(i);
    }
    return num;
}

// 参数约束前置校验（与 tiling 的 CheckParam 判据一致，但放在 aclnn 层返回 161002）。
// 只靠 tiling 拒绝会被映射成 561000（内部错误），调用方无法按参数错误分类（issue #10177）。
bool CheckParamsAtAclnnLayer(const aclTensor* logits, const aclTensor* target, const aclTensor* gmax,
                             int64_t vocabStartIndex, int64_t vocabEndIndex)
{
    const auto& logitsShape = logits->GetViewShape();
    const int64_t dimNum = static_cast<int64_t>(logitsShape.GetDimNum());
    if (dimNum < PARAM_MIN_DIM_NUM || dimNum > PARAM_MAX_DIM_NUM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the dim num of vocabParallelLogits must be 2 or 3, but got %ld.", dimNum);
        return false;
    }
    const int64_t vLocal = logitsShape.GetDim(dimNum - 1);
    if (vLocal < PARAM_MIN_V_LOCAL || vLocal > PARAM_MAX_V_LOCAL) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "V_local must be within [16, 204800], but got %ld.", vLocal);
        return false;
    }
    const int64_t n = ShapeElementCount(logitsShape) / vLocal;
    // N 的下界同时拒绝空 Tensor（N == 0），与资料「不支持空 Tensor」一致
    if (n < 1 || n > PARAM_MAX_N) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "N must be within [1, 32768], but got %ld.", n);
        return false;
    }
    const op::DataType logitsType = logits->GetDataType();
    if (logitsType != op::DataType::DT_FLOAT && logitsType != op::DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "vocabParallelLogits dtype must be FLOAT or BFLOAT16.");
        return false;
    }
    const int64_t align = (logitsType == op::DataType::DT_BF16) ? PARAM_ALIGN_BF16 : PARAM_ALIGN_FP32;
    if (vLocal % align != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "V_local must be a multiple of %ld for this dtype, but got %ld.", align,
                vLocal);
        return false;
    }
    if (target->GetDataType() != op::DataType::DT_INT32) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "target dtype must be INT32.");
        return false;
    }
    if (gmax->GetDataType() != logitsType) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "globalLogitsMax dtype must be the same as vocabParallelLogits.");
        return false;
    }
    // target / globalLogitsMax 与 logits 的前若干维元素数一致（tiling 同判据）
    if (ShapeElementCount(target->GetViewShape()) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the element num of target must equal N (%ld), but got %ld.", n,
                ShapeElementCount(target->GetViewShape()));
        return false;
    }
    if (ShapeElementCount(gmax->GetViewShape()) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the element num of globalLogitsMax must equal N (%ld), but got %ld.", n,
                ShapeElementCount(gmax->GetViewShape()));
        return false;
    }
    if (vocabEndIndex <= vocabStartIndex) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "vocabEndIndex (%ld) must be greater than vocabStartIndex (%ld).",
                vocabEndIndex, vocabStartIndex);
        return false;
    }
    if (vocabEndIndex - vocabStartIndex != vLocal) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "vocabEndIndex - vocabStartIndex must equal V_local (%ld), but got %ld.",
                vLocal, vocabEndIndex - vocabStartIndex);
        return false;
    }
    if (dimNum == PARAM_DIM_3D) {
        // 3D 非连续：除行 stride 外还要求 S/B 维连续（stride[0] == B * stride[1]）。
        // strides 长度与维数不一致时无法判断连续性，按非法参数拒绝，而不是静默放行。
        const auto& strides = logits->GetViewStrides();
        if (strides.size() != static_cast<size_t>(PARAM_DIM_3D)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "the stride num of vocabParallelLogits must be 3 for 3D input, but got %zu.", strides.size());
            return false;
        }
        const int64_t strideS = strides[0];
        const int64_t strideB = strides[1];
        if (strideS != logitsShape.GetDim(1) * strideB) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "for 3D input the S axis must be contiguous: stride[0] (%ld) must equal B * stride[1] (%ld).",
                    strideS, logitsShape.GetDim(1) * strideB);
            return false;
        }
    }
    return true;
}

} // namespace

namespace {

aclnnStatus InplaceCrossEntropySumExpAndIndexLogitCommonProcess(
    aclTensor* vocabParallelLogits, const aclTensor* target, const aclTensor* globalLogitsMax, int64_t vocabStartIndex,
    int64_t vocabEndIndex, const aclTensor* predictedLogits, const aclTensor* sumExpLogits,
    const aclTensor* targetOffset, const aclTensor* targetMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_COND(vocabParallelLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "vocabParallelLogits is nullptr.");
    CHECK_COND(target != nullptr, ACLNN_ERR_PARAM_NULLPTR, "target is nullptr.");
    CHECK_COND(globalLogitsMax != nullptr, ACLNN_ERR_PARAM_NULLPTR, "globalLogitsMax is nullptr.");
    CHECK_COND(predictedLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "predictedLogits is nullptr.");
    CHECK_COND(sumExpLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "sumExpLogits is nullptr.");
    CHECK_COND(targetOffset != nullptr, ACLNN_ERR_PARAM_NULLPTR, "targetOffset is nullptr.");
    CHECK_COND(targetMask != nullptr, ACLNN_ERR_PARAM_NULLPTR, "targetMask is nullptr.");
    CHECK_COND(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR, "workspaceSize is nullptr.");
    CHECK_COND(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "executor is nullptr.");
    CHECK_COND(CheckParamsAtAclnnLayer(vocabParallelLogits, target, globalLogitsMax, vocabStartIndex, vocabEndIndex),
               ACLNN_ERR_PARAM_INVALID, "the aclnn parameter check failed (see the log above).");

    // 四个输出必须与 target 同 shape：出参声明得比 target 小会放行，kernel 仍按 target 元素数
    // 写回 → 越界写显存。校验放在 aclnn 层，返回参数错误 161002（tiling 拒绝只能映射成 561000）。
    const aclTensor* checkedOutputs[] = {predictedLogits, sumExpLogits, targetOffset, targetMask};
    const char* checkedOutputNames[] = {"predictedLogits", "sumExpLogits", "targetOffset", "targetMask"};
    const auto& targetViewShape = target->GetViewShape();
    for (size_t i = 0; i < sizeof(checkedOutputs) / sizeof(checkedOutputs[0]); ++i) {
        const auto& outViewShape = checkedOutputs[i]->GetViewShape();
        bool sameAsTarget = (outViewShape.GetDimNum() == targetViewShape.GetDimNum());
        for (size_t d = 0; sameAsTarget && d < outViewShape.GetDimNum(); ++d) {
            sameAsTarget = (outViewShape.GetDim(d) == targetViewShape.GetDim(d));
        }
        CHECK_COND(sameAsTarget, ACLNN_ERR_PARAM_INVALID, "%s shape must equal target shape (output shape mismatch).",
                   checkedOutputNames[i]);
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // vocabParallelLogits：CreateView 零拷贝保留非连续 stride（不支持转连续，原地语义需要）
    aclTensor* logitsRef = uniqueExecutor->CreateView(
        vocabParallelLogits, vocabParallelLogits->GetViewShape(), vocabParallelLogits->GetStorageShape(),
        vocabParallelLogits->GetViewStrides(), vocabParallelLogits->GetViewOffset());
    CHECK_COND(logitsRef != nullptr, ACLNN_ERR_INNER_NULLPTR, "CreateView for vocabParallelLogits failed.");

    // target / globalLogitsMax 是只读小张量，直接转连续
    target = l0op::Contiguous(target, uniqueExecutor.get());
    CHECK_COND(target != nullptr, ACLNN_ERR_INNER_NULLPTR, "Contiguous target failed.");

    globalLogitsMax = l0op::Contiguous(globalLogitsMax, uniqueExecutor.get());
    CHECK_COND(globalLogitsMax != nullptr, ACLNN_ERR_INNER_NULLPTR, "Contiguous globalLogitsMax failed.");

    // 输出（predicted / sum_exp / offset / mask）由调用方分配，均为连续张量；
    // exp 不单独分配 —— 它被折叠成 logitsRef 本身（in-place 输出）
    bool ok = l0op::InplaceCrossEntropySumExpAndIndexLogit(logitsRef, target, globalLogitsMax, vocabStartIndex,
                                                           vocabEndIndex, predictedLogits, sumExpLogits, targetOffset,
                                                           targetMask, uniqueExecutor.get());
    CHECK_RET(ok, ACLNN_ERR_INNER);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
    aclTensor* vocabParallelLogits, const aclTensor* target, const aclTensor* globalLogitsMax, int64_t vocabStartIndex,
    int64_t vocabEndIndex, const aclTensor* predictedLogits, const aclTensor* sumExpLogits,
    const aclTensor* targetOffset, const aclTensor* targetMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceCrossEntropySumExpAndIndexLogit,
                   DFX_IN(vocabParallelLogits, target, globalLogitsMax, vocabStartIndex, vocabEndIndex),
                   DFX_OUT(predictedLogits, sumExpLogits, targetOffset, targetMask));
    return InplaceCrossEntropySumExpAndIndexLogitCommonProcess(
        vocabParallelLogits, target, globalLogitsMax, vocabStartIndex, vocabEndIndex, predictedLogits, sumExpLogits,
        targetOffset, targetMask, workspaceSize, executor);
}

aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogit(void* workspace, uint64_t workspaceSize,
                                                        aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceCrossEntropySumExpAndIndexLogit);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
