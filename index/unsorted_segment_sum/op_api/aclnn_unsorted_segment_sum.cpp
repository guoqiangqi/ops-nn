/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_unsorted_segment_sum.cpp
 * \brief
 */

#include "aclnn_unsorted_segment_sum.h"
#include "unsorted_segment_sum.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 数据支持的维度大小
static constexpr size_t MIN_INPUT_DIM_NUM = 0;
static constexpr size_t MAX_INPUT_DIM_NUM = 8;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DATA = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16,
    op::DataType::DT_INT32, op::DataType::DT_INT64,   op::DataType::DT_UINT32,
    op::DataType::DT_UINT64};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_IDS = {op::DataType::DT_INT32,
                                                                           op::DataType::DT_INT64};

static bool CheckNotNull(const aclTensor* x, const aclTensor* segmentIds, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(segmentIds, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* segmentIds, const aclTensor* out)
{
    // 检查数据类型是否在算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST_DATA, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(segmentIds, DTYPE_SUPPORT_LIST_IDS, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, x->GetDataType(), return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* segmentIds, int64_t numSegments, const aclTensor* out)
{
    OP_CHECK_MIN_DIM(x, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(x, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(segmentIds, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(segmentIds, MAX_INPUT_DIM_NUM, return false);

    auto xShape = x->GetViewShape();
    auto idsShape = segmentIds->GetViewShape();
    auto xRank = xShape.GetDimNum();
    auto idsRank = idsShape.GetDimNum();

    // x的维度个数需 >= segmentIds的维度个数
    if (xRank < idsRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "the rank of x[%zu] should not be less than the rank of segment_ids[%zu].",
                static_cast<size_t>(xRank), static_cast<size_t>(idsRank));
        return false;
    }

    // 以segmentIds的维度个数为基准，x与segmentIds存在不一致的维度
    for (size_t i = 0; i < idsRank; i++) {
        auto xDim = xShape.GetDim(i);
        auto idsDim = idsShape.GetDim(i);
        if (xDim >= 0 && idsDim >= 0 && xDim != idsDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "the dim %zu of segment_ids[%ld] does not match the dim %zu of x[%ld].", i, idsDim, i, xDim);
            return false;
        }
    }

    // 定量关系：out的维度个数 = x的维度个数 - segmentIds的维度个数 + 1
    auto outShape = out->GetViewShape();
    if (outShape.GetDimNum() != xRank - idsRank + 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "the rank of out[%zu] should be the rank of x[%zu] minus the rank of segment_ids[%zu] plus 1.",
                static_cast<size_t>(outShape.GetDimNum()), static_cast<size_t>(xRank), static_cast<size_t>(idsRank));
        return false;
    }

    // 定量关系：out的第一维数量 = numSegments
    auto outDim0 = outShape.GetDim(0);
    if (outDim0 >= 0 && outDim0 != numSegments) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "the dim 0 of out[%ld] should be equal to numSegments[%ld].", outDim0, numSegments);
        return false;
    }

    // 定量关系：out的尾部维数量 = x的尾部维数量
    for (size_t i = 1; i < outShape.GetDimNum(); i++) {
        auto xDim = xShape.GetDim(i + idsRank - 1);
        auto outDim = outShape.GetDim(i);
        if (xDim >= 0 && outDim >= 0 && xDim != outDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "the dim %zu of out[%ld] does not match the dim %zu of x[%ld].", i, outDim, i + idsRank - 1, xDim);
            return false;
        }
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* segmentIds, int64_t numSegments,
                               const aclTensor* out)
{
    CHECK_RET(CheckNotNull(x, segmentIds, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, segmentIds, out), ACLNN_ERR_PARAM_INVALID);
    if (numSegments <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "numSegments should be greater than 0, but got %ld.", numSegments);
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_RET(CheckShape(x, segmentIds, numSegments, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUnsortedSegmentSumGetWorkspaceSize(const aclTensor* x, const aclTensor* segmentIds,
                                                    int64_t numSegments, aclTensor* out, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnUnsortedSegmentSum, DFX_IN(x, segmentIds, numSegments), DFX_OUT(out));

    // 固定写法，参数检查
    auto ret = CheckParams(x, segmentIds, numSegments, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 将输入 x 转换成连续的 tensor
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_RUNTIME_ERROR);

    // 将输入 segmentIds 转换成连续的 tensor
    auto segmentIdsContiguous = l0op::Contiguous(segmentIds, uniqueExecutor.get());
    CHECK_RET(segmentIdsContiguous != nullptr, ACLNN_ERR_RUNTIME_ERROR);

    auto numSegmentsTensor = uniqueExecutor.get()->ConvertToTensor(&numSegments, 1, op::DataType::DT_INT64);
    CHECK_RET(numSegmentsTensor != nullptr, ACLNN_ERR_RUNTIME_ERROR);

    // 执行 L0 算子
    auto ussOut = l0op::UnsortedSegmentSum(xContiguous, segmentIdsContiguous, numSegmentsTensor, out->GetViewShape(),
                                           uniqueExecutor.get());
    CHECK_RET(ussOut != nullptr, ACLNN_ERR_RUNTIME_ERROR);

    // 将计算结果拷贝到输出 data 上
    auto viewCopyResult = l0op::ViewCopy(ussOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_RUNTIME_ERROR);

    // 获取计算过程中需要使用的 workspace 大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUnsortedSegmentSum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnUnsortedSegmentSum);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
