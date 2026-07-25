/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_in_training_reduce_v2.h"
#include "in_training_reduce_v2_l0.h"
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
static constexpr size_t RANK_4D = 4;
static constexpr size_t RANK_5D = 5;
static constexpr size_t ND_MIN_DIM_NUM = 2;
static constexpr size_t ND_MAX_DIM_NUM = 8;
static constexpr size_t DIM_ZERO = 0;
static constexpr size_t DIM_ONE = 1;
static constexpr size_t TENSOR_NUM = 2;

// x 支持 fp16/fp32/bf16；sum/squareSum 恒 fp32。
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_IN = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_OUT = {op::DataType::DT_FLOAT};

static bool CheckNotNull(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(sum, return false);
    OP_CHECK_NULL(squareSum, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST_IN, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(sum, DTYPE_SUPPORT_LIST_OUT, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(squareSum, DTYPE_SUPPORT_LIST_OUT, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    auto xFormat = x->GetStorageFormat();
    // 一期支持 NCHW（4D）/ NCDHW（5D）；输出 ND。
    if (xFormat != op::Format::FORMAT_NCHW && xFormat != op::Format::FORMAT_NCDHW &&
        xFormat != op::Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of x only supports [NCHW/NCDHW/ND], but format is [%s].",
                op::ToString(xFormat).GetString());
        return false;
    }
    if (sum->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of sum only supports [ND], but format is [%s].",
                op::ToString(sum->GetStorageFormat()).GetString());
        return false;
    }
    if (squareSum->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of squareSum only supports [ND], but format is [%s].",
                op::ToString(squareSum->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

// InstanceNorm 语义：保留 N,C，规约空间轴 → 输出 shape 与 x 同 rank，dim0=N、dim1=C、其余置 1。
static bool CheckShape(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    auto xShape = x->GetViewShape();
    auto sumShape = sum->GetViewShape();
    auto squareSumShape = squareSum->GetViewShape();
    size_t xRank = xShape.GetDimNum();
    auto xFormat = x->GetStorageFormat();

    // rank 校验按 format 分路，与 tiling 层一致：NCHW→4D，NCDHW→5D，ND→2~8D
    if (xFormat == op::Format::FORMAT_NCHW) {
        OP_CHECK(xRank == RANK_4D,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "It is expected rank of x is 4 when format is NCHW, but got %zu",
                         xRank),
                 return false);
    } else if (xFormat == op::Format::FORMAT_NCDHW) {
        OP_CHECK(xRank == RANK_5D,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "It is expected rank of x is 5 when format is NCDHW, but got %zu",
                         xRank),
                 return false);
    } else { // ND
        OP_CHECK(xRank >= ND_MIN_DIM_NUM && xRank <= ND_MAX_DIM_NUM,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "It is expected rank of x is in [2, 8] when format is ND, but got %zu",
                         xRank),
                 return false);
    }
    OP_CHECK(sumShape.GetDimNum() == xRank && squareSumShape.GetDimNum() == xRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "It is expected dimNum of sum/squareSum equals to x rank(%zu), but got sum %zu / squareSum %zu",
                     xRank, sumShape.GetDimNum(), squareSumShape.GetDimNum()),
             return false);

    int64_t n = xShape.GetDim(DIM_ZERO);
    int64_t c = xShape.GetDim(DIM_ONE);
    // 输出 dim0=N、dim1=C、空间轴均为 1。
    for (auto* outShape : {&sumShape, &squareSumShape}) {
        if (outShape->GetDim(DIM_ZERO) != n || outShape->GetDim(DIM_ONE) != c) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "It is expected sum/squareSum [N,C]=[%ld,%ld], but got [%ld,%ld].", n, c,
                    outShape->GetDim(DIM_ZERO), outShape->GetDim(DIM_ONE));
            return false;
        }
        for (size_t d = DIM_ONE + 1; d < xRank; ++d) {
            if (outShape->GetDim(d) != 1) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "It is expected sum/squareSum spatial dim %zu == 1, but got %ld.", d,
                        outShape->GetDim(d));
                return false;
            }
        }
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, aclTensor* sum, aclTensor* squareSum)
{
    CHECK_RET(CheckDtypeValid(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnInTrainingReduceV2GetWorkspaceSize(const aclTensor* x, aclTensor* sum, aclTensor* squareSum,
                                                    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInTrainingReduceV2, DFX_IN(x), DFX_OUT(sum, squareSum));
    // 固定写法，创建 OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x, sum, squareSum), ACLNN_ERR_PARAM_NULLPTR);

    // 空 Tensor / R=0：sum、squareSum 填 0 后直接返回（对齐 spec boundary、invariant zero_input_zero_output）
    if (x->IsEmpty() || sum->IsEmpty() || squareSum->IsEmpty()) {
        auto ret = op::ProcessEmptyTensorWithValue(sum, 0, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        ret = op::ProcessEmptyTensorWithValue(squareSum, 0, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto ret = CheckParams(x, sum, squareSum);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输入连续化
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // L0 计算：输出 shape 直接取 sum 的 view shape（[N,C,1,1] / [N,C,1,1,1]），无需 squeeze/unsqueeze
    std::array<aclTensor*, TENSOR_NUM> outTensor =
        l0op::InTrainingReduceV2(xContiguous, sum->GetViewShape(), uniqueExecutor.get());
    CHECK_RET(outTensor[0] != nullptr && outTensor[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 结果拷贝回用户输出
    auto viewCopySum = l0op::ViewCopy(outTensor[0], sum, uniqueExecutor.get());
    CHECK_RET(viewCopySum != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopySquareSum = l0op::ViewCopy(outTensor[1], squareSum, uniqueExecutor.get());
    CHECK_RET(viewCopySquareSum != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInTrainingReduceV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInTrainingReduceV2);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
