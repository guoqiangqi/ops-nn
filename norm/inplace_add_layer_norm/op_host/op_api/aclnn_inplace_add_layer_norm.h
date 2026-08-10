/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_INPLACE_ADD_LAYER_NORM_H_
#define OP_API_INC_LEVEL2_ACLNN_INPLACE_ADD_LAYER_NORM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnInplaceAddLayerNorm的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：Add + LayerNorm 的原位融合算子。将加法结果做层归一化，归一化结果原地写回x1Ref，
 * 加法结果原地写回x2Ref，并输出均值mean与标准差的倒数rstd。
 * 计算公式：
 *     x = x1 + x2 + biasOptional
 *     rstd = 1 / sqrt(Var(x) + epsilon)
 *     y = (x - E(x)) * rstd * gamma + beta
 * 其中 E(x) 表示均值，Var(x) 表示方差，均在算子内部计算得到。
 *
 * @param [in|out] x1Ref:
 * 公式中的输入`x1`，同时作为归一化结果`y`的原位输出。数据类型支持BFLOAT16、FLOAT、FLOAT16，
 * shape维度需要小于或等于8维，数据格式支持ND。
 * @param [in|out] x2Ref:
 * 公式中的输入`x2`，同时作为加法结果`x`的原位输出。数据类型、shape需要与x1Ref一致，数据格式支持ND。
 * @param [in] gamma:
 * 公式中的输入`gamma`，数据类型需要与x1Ref一致，数据格式支持ND。
 * @param [in] beta:
 * 公式中的输入`beta`，数据类型需要与x1Ref一致，数据格式支持ND。
 * @param [in] biasOptional:
 * 公式中的可选输入`biasOptional`，可为nullptr。数据类型需要与x1Ref一致，数据格式支持ND。
 * @param [in] epsilon: double类型，层归一化中用到的防止除0的参数，对应公式中的epsilon。
 * @param [in] additionalOutput: bool类型，表示是否输出加法结果x(原地写回x2Ref)。
 * @param [in] meanOut:
 * 公式中的输出`mean`，数据类型支持FLOAT，数据格式支持ND。
 * @param [in] rstdOut:
 * 公式中的输出`rstd`，数据类型支持FLOAT，数据格式支持ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnInplaceAddLayerNormGetWorkspaceSize(aclTensor* x1Ref, aclTensor* x2Ref,
                                                               const aclTensor* gamma, const aclTensor* beta,
                                                               const aclTensor* biasOptional, double epsilon,
                                                               bool additionalOutput, aclTensor* meanOut,
                                                               aclTensor* rstdOut, uint64_t* workspaceSize,
                                                               aclOpExecutor** executor);

/**
 * @brief aclnnInplaceAddLayerNorm的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu
 * device侧申请的workspace大小，由第一段接口aclnnInplaceAddLayerNormGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnInplaceAddLayerNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                               aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_INPLACE_ADD_LAYER_NORM_H_
