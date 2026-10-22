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
 * \file aclnn_situ_glu.cpp
 * \brief aclnnSituGlu（V1 兼容接口）与 aclnnSituGluV2（weight/group_index/high_precision 扩展接口）。
 */

#include "aclnn_situ_glu.h"
#include "situ_glu.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_util.h"
#include "op_api/level2_base_nn.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace {
constexpr int64_t SPLIT_FACTOR = 2;
constexpr int64_t MIN_RANK = 1;
constexpr int64_t MAX_RANK = 8;
const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                            DataType::DT_BF16};

struct SituGluAttrPack {
    int64_t dim = -1;
    double beta = 1.0;
    double linearBeta = 0.0;
    bool activateLeft = true;
    bool highPrecision = true;
};

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

// 返回归一化后的正数 dim；非法返回 -1。
static int64_t NormalizeDim(int64_t dim, int64_t rank)
{
    int64_t actualDim = dim < 0 ? dim + rank : dim;
    if (actualDim < 0 || actualDim >= rank) {
        return -1;
    }
    return actualDim;
}

static bool CheckDtype(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    if (out->GetDataType() != x->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out dtype should be same as x, got x dtype %s, out dtype %s.",
                op::ToString(x->GetDataType()).GetString(), op::ToString(out->GetDataType()).GetString());
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* out, int64_t dim, int64_t& cutDim)
{
    int64_t xRank = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    if (xRank < MIN_RANK || xRank > MAX_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank of x should be in [%ld, %ld], but got %ld.", MIN_RANK, MAX_RANK, xRank);
        return false;
    }
    cutDim = NormalizeDim(dim, xRank);
    if (cutDim < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim should be in [%ld, %ld], but got %ld.", -xRank, xRank - 1, dim);
        return false;
    }
    int64_t cutDimSize = x->GetViewShape().GetDim(cutDim);
    if (cutDimSize % SPLIT_FACTOR != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x size at dim %ld should be divisible by %ld, but got %ld.", cutDim,
                SPLIT_FACTOR, cutDimSize);
        return false;
    }

    const auto& xShape = x->GetViewShape();
    const auto& outShape = out->GetViewShape();
    if (static_cast<int64_t>(outShape.GetDimNum()) != xRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank of out should be same as x, got %ld, expected %ld.",
                static_cast<int64_t>(outShape.GetDimNum()), xRank);
        return false;
    }
    for (int64_t i = 0; i < xRank; ++i) {
        int64_t expected = (i == cutDim) ? cutDimSize / SPLIT_FACTOR : xShape.GetDim(i);
        if (outShape.GetDim(i) != expected) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out dim[%ld] should be %ld, but got %ld.", i, expected,
                    outShape.GetDim(i));
            return false;
        }
    }
    return true;
}

static bool CheckWeight(const aclTensor* weightOptional, const aclTensor* x, int64_t cutDim)
{
    if (weightOptional == nullptr) {
        return true;
    }
    if (weightOptional->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight dtype should be FLOAT, got %s.",
                op::ToString(weightOptional->GetDataType()).GetString());
        return false;
    }
    const auto& xShape = x->GetViewShape();
    int64_t expectedNum = 1;
    for (int64_t i = 0; i < cutDim; ++i) {
        expectedNum *= xShape.GetDim(i);
    }
    const auto& wShape = weightOptional->GetViewShape();
    int64_t weightNum = 1;
    for (size_t i = 0; i < wShape.GetDimNum(); ++i) {
        weightNum *= wShape.GetDim(i);
    }
    if (weightNum != expectedNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "weight element num should be equal to the product of x dims before the dim axis, got %ld, "
                "expected %ld.",
                weightNum, expectedNum);
        return false;
    }
    return true;
}

static bool CheckGroupIndex(const aclTensor* groupIndexOptional)
{
    if (groupIndexOptional == nullptr) {
        return true;
    }
    if (groupIndexOptional->GetDataType() != DataType::DT_INT64) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index dtype should be INT64, got %s.",
                op::ToString(groupIndexOptional->GetDataType()).GetString());
        return false;
    }
    const auto& giShape = groupIndexOptional->GetViewShape();
    if (giShape.GetDimNum() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index should be 1-dimensional, got %zu dims.", giShape.GetDimNum());
        return false;
    }
    if (giShape.GetDim(0) <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index should be non-empty, got element num %ld.", giShape.GetDim(0));
        return false;
    }
    return true;
}

static aclnnStatus GetWorkspaceSizeCommon(const aclTensor* x, const aclTensor* weightOptional,
                                          const aclTensor* groupIndexOptional, const SituGluAttrPack& attr,
                                          aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    CHECK_RET(CheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(x, out), ACLNN_ERR_PARAM_INVALID);
    int64_t cutDim = -1;
    CHECK_RET(CheckShape(x, out, attr.dim, cutDim), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckWeight(weightOptional, x, cutDim), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckGroupIndex(groupIndexOptional), ACLNN_ERR_PARAM_INVALID);

    // 空Tensor：空进空出
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的Tensor
    auto contiguousX = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(contiguousX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* contiguousWeight = nullptr;
    if (weightOptional != nullptr) {
        contiguousWeight = l0op::Contiguous(weightOptional, uniqueExecutor.get());
        CHECK_RET(contiguousWeight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    const aclTensor* contiguousGroupIndex = nullptr;
    if (groupIndexOptional != nullptr) {
        contiguousGroupIndex = l0op::Contiguous(groupIndexOptional, uniqueExecutor.get());
        CHECK_RET(contiguousGroupIndex != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 调用SituGlu算子kernel（weight/group_index 缺省时传 nullptr）
    auto situGluOut = l0op::SituGlu(contiguousX, contiguousWeight, contiguousGroupIndex, attr.dim, attr.beta,
                                    attr.linearBeta, attr.activateLeft, attr.highPrecision, uniqueExecutor.get());
    CHECK_RET(situGluOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(situGluOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnSituGluGetWorkspaceSize(const aclTensor* x, int64_t dim, double beta, double linearBeta,
                                         bool activateLeft, const aclTensor* out, uint64_t* workspaceSize,
                                         aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSituGlu, DFX_IN(x, dim, beta, linearBeta, activateLeft), DFX_OUT(out));
    SituGluAttrPack attr;
    attr.dim = dim;
    attr.beta = beta;
    attr.linearBeta = linearBeta;
    attr.activateLeft = activateLeft;
    attr.highPrecision = true;
    return GetWorkspaceSizeCommon(x, nullptr, nullptr, attr, const_cast<aclTensor*>(out), workspaceSize, executor);
}

aclnnStatus aclnnSituGluV2GetWorkspaceSize(const aclTensor* x, const aclTensor* weightOptional,
                                           const aclTensor* groupIndexOptional, int64_t dim, double beta,
                                           double linearBeta, bool activateLeft, bool highPrecision,
                                           const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSituGluV2,
                   DFX_IN(x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft, highPrecision),
                   DFX_OUT(out));
    SituGluAttrPack attr;
    attr.dim = dim;
    attr.beta = beta;
    attr.linearBeta = linearBeta;
    attr.activateLeft = activateLeft;
    attr.highPrecision = highPrecision;
    return GetWorkspaceSizeCommon(x, weightOptional, groupIndexOptional, attr, const_cast<aclTensor*>(out),
                                  workspaceSize, executor);
}

aclnnStatus aclnnSituGlu(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSituGlu);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnSituGluV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSituGluV2);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
