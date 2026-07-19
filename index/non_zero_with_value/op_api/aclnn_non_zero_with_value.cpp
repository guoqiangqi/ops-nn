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
 * \file aclnn_non_zero_with_value.cpp
 * \brief
 */
#include "aclnn_non_zero_with_value.h"
#include "aclnn_kernels/contiguous.h"
#include "non_zero_with_value.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/make_op_executor.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// A5(arch35) 对齐 A2 实机:仅 float32、严格 2D、transpose=true、index dtype = int32。
constexpr size_t INPUT_RANK_2D = 2;

inline static bool CheckNotNull(const aclTensor* x, const aclTensor* valueOut, const aclTensor* indexOut,
                                const aclTensor* countOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(valueOut, return false);
    OP_CHECK_NULL(indexOut, return false);
    OP_CHECK_NULL(countOut, return false);
    return true;
}

inline static bool CheckDtypeValid(const aclTensor* x, const aclTensor* valueOut, const aclTensor* indexOut,
                                   const aclTensor* countOut)
{
    OP_CHECK_DTYPE_NOT_MATCH(x, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(valueOut, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(indexOut, op::DataType::DT_INT32, return false);
    OP_CHECK_DTYPE_NOT_MATCH(countOut, op::DataType::DT_INT32, return false);
    return true;
}

inline static bool CheckShape(const aclTensor* x)
{
    // 严格 2D(对齐 A2 实机 / arch35 tiling)。
    OP_CHECK_WRONG_DIMENSION(x, INPUT_RANK_2D, return false);
    return true;
}

inline static bool CheckAttr(bool transpose, int64_t dtype)
{
    // 仅支持 transpose=true(坐标主序);false 在 A2 无实现,A5 不交付。
    if (!transpose) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "NonZeroWithValue only supports transpose=true on Ascend950.");
        return false;
    }
    // 仅支持 index dtype = int32。
    if (static_cast<op::DataType>(dtype) != op::DataType::DT_INT32) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "NonZeroWithValue only supports dtype=int32(3), got %ld.", dtype);
        return false;
    }
    return true;
}

inline static aclnnStatus CheckParams(const aclTensor* x, bool transpose, int64_t dtype, const aclTensor* valueOut,
                                      const aclTensor* indexOut, const aclTensor* countOut)
{
    CHECK_RET(CheckNotNull(x, valueOut, indexOut, countOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, valueOut, indexOut, countOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAttr(transpose, dtype), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNonZeroWithValueGetWorkspaceSize(const aclTensor* x, bool transpose, int64_t dtype,
                                                  aclTensor* valueOut, aclTensor* indexOut, aclTensor* countOut,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnNonZeroWithValue, DFX_IN(x, transpose, dtype), DFX_OUT(valueOut, indexOut, countOut));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(x, transpose, dtype, valueOut, indexOut, countOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，将输入x转换成连续的tensor
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 输出为静态 max-size(value=[numel]/index=[2*numel]/count=[1]),由 infershape 静态推导,
    // 无数据依赖 shape,故直接以调用方申请的 ViewShape 作为 Storage/Original shape。
    valueOut->SetStorageShape(valueOut->GetViewShape());
    valueOut->SetOriginalShape(valueOut->GetViewShape());
    indexOut->SetStorageShape(indexOut->GetViewShape());
    indexOut->SetOriginalShape(indexOut->GetViewShape());
    countOut->SetStorageShape(countOut->GetViewShape());
    countOut->SetOriginalShape(countOut->GetViewShape());

    // 调用主体计算函数(不产出数据依赖 OutShape)。
    l0op::NonZeroWithValue(xContiguous, valueOut, indexOut, countOut, transpose, static_cast<op::DataType>(dtype),
                           uniqueExecutor.get());

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNonZeroWithValue(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnNonZeroWithValue);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
