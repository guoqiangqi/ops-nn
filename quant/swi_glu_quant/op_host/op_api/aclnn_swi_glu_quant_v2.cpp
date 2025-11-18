/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_swi_glu_quant_v2.h"
#include "swi_glu_quant.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {

static constexpr size_t MAX_DIM_LEN = 8;
static constexpr size_t DSTTYPE_TWO = 2;
static constexpr size_t DSTTYPE_TWO_NINE = 29;

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_QUANT = {op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_GROUP = {op::DataType::DT_INT32};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_OUT_Y = {op::DataType::DT_INT8, op::DataType::DT_INT4};

inline static bool CheckNotNull(const aclTensor *x, const aclTensor *yOut, const aclTensor *scaleOut) {
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(scaleOut, return false);
    OP_CHECK_NULL(yOut, return false);
    return true;
}

inline static bool CheckDtypeValid(const aclTensor *x, const aclTensor *smoothScalesOptional,
                                   const aclTensor *offsetsOptional, const aclTensor *groupIndexOptional,
                                   const aclTensor* yOut, const aclTensor *scaleOut) {
    OP_CHECK_DTYPE_NOT_SUPPORT(x, AICORE_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, DTYPE_SUPPORT_LIST_OUT_Y, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(scaleOut, DTYPE_SUPPORT_LIST_QUANT, return false);
    if (smoothScalesOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(smoothScalesOptional, DTYPE_SUPPORT_LIST_QUANT, return false);
    }
    if (offsetsOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(offsetsOptional, DTYPE_SUPPORT_LIST_QUANT, return false);
    }
    if (groupIndexOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(groupIndexOptional, DTYPE_SUPPORT_LIST_GROUP, return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* x, int64_t groupListTypeOptional, int64_t dstType,
                       const aclTensor* yOut, const aclTensor* scaleOut) {
    OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(yOut, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(scaleOut, MAX_DIM_LEN, return false);
    if (groupListTypeOptional != 0 && groupListTypeOptional != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "groupListType can only be 0 or 1");
        return false;
    }
    if (dstType != DSTTYPE_TWO && dstType != DSTTYPE_TWO_NINE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstType can only be 2 or 29");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor *x, const aclTensor *smoothScalesOptional,
                               const aclTensor *offsetsOptional, const aclTensor *groupIndexOptional,
                               bool activateLeft, char *quantModeOptional, int64_t groupListTypeOptional, int64_t dstType,
                               const aclTensor *yOut, const aclTensor *scaleOut) {
  // 1. 检查参数是否为空指针
  CHECK_RET(CheckNotNull(x, yOut, scaleOut), ACLNN_ERR_PARAM_NULLPTR);

  // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
  CHECK_RET(CheckDtypeValid(x, smoothScalesOptional, offsetsOptional, groupIndexOptional, yOut, scaleOut),
                            ACLNN_ERR_PARAM_INVALID);

  // 3. 检查输入形状是否满足
  CHECK_RET(CheckShape(x, groupListTypeOptional, dstType, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}
}

aclnnStatus aclnnSwiGluQuantV2GetWorkspaceSize(const aclTensor *x, const aclTensor *smoothScalesOptional,
                                             const aclTensor *offsetsOptional, const aclTensor *groupIndexOptional,
                                             bool activateLeft, char *quantModeOptional,
                                             int64_t groupListTypeOptional, int64_t dstType, const aclTensor *yOut,
                                             const aclTensor *scaleOut, uint64_t *workspaceSize,
                                             aclOpExecutor **executor) {
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSwiGluQuantV2,
                  DFX_IN(x, smoothScalesOptional, offsetsOptional, groupIndexOptional,
                         activateLeft, quantModeOptional, groupListTypeOptional, dstType),
                  DFX_OUT(yOut, scaleOut));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    // 固定写法，参数检查
    auto ret = CheckParams(x, smoothScalesOptional, offsetsOptional, groupIndexOptional, activateLeft, 
                           quantModeOptional, groupListTypeOptional, dstType, yOut, scaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空tensor处理
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 调用l0算子SwiGluQuant进行计算
    auto [yResult, scaleResult] = l0op::SwiGluQuant(x, smoothScalesOptional, offsetsOptional, groupIndexOptional,
                                                    activateLeft, quantModeOptional, groupListTypeOptional, dstType,
                                                    yOut, scaleOut, uniqueExecutor.get());
    CHECK_RET(yResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSwiGluQuantV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnSwiGluQuantV2);

    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
#ifdef __cplusplus
}
#endif