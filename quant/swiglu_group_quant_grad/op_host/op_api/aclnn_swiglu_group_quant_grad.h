/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_GRAD_H_
#define OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_GRAD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSwigluGroupQuantGrad的第一段接口，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * @param [in] gradY: 反向传播梯度输入，npu device侧的aclTensor，
 * 数据类型支持float16、bfloat16、float32，数据格式支持ND。
 * @param [in] x: 前向传播原始输入，npu device侧的aclTensor，
 * 数据类型支持float16、bfloat16、float32，数据格式支持ND。
 * @param [in] topkWeightOptional: 可选输入，topk权重，npu device侧的aclTensor，
 * 数据类型支持float32，数据格式支持ND。
 * @param [in] yOriginOptional: 可选输入，前向传播输出（量化前），npu device侧的aclTensor，
 * 数据类型支持float16、bfloat16、float32，数据格式支持ND。
 * @param [in] groupIndexOptional: 可选输入，分组索引，npu device侧的aclTensor，
 * 数据类型支持int64，数据格式支持ND。
 * @param [in] clampValue: clamp值，host侧的aclScalar，数据类型float。
 * @param [in] gradX: 输出梯度，npu device侧的aclTensor，
 * 数据类型与输入x相同，数据格式支持ND。
 * @param [in] gradWeightOptional: 可选输出，权重梯度，npu device侧的aclTensor，
 * 数据类型支持float32，数据格式支持ND。
 * @param [out] workspaceSize: 返回需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* topkWeightOptional,
    const aclTensor* yOriginOptional, const aclTensor* groupIndexOptional,
    double clampValue, const aclTensor* gradX, const aclTensor* gradWeightOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnSwigluGroupQuantGrad的第二段接口，执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSwigluGroupQuantGrad(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SWIGLU_GROUP_QUANT_GRAD_H_