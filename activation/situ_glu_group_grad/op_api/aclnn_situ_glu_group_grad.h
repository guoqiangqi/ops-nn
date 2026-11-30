/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_GRAD_H_
#define OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_GRAD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSituGluGroupGrad的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * 算子功能：SiTU门控线性单元（SiTU Gated Linear Unit）激活的反向梯度计算。根据上游梯度gradY与前向输入x，
 *           计算输入x的梯度gradX与weight的梯度gradWeight；传入可选输入weight时按行对gradX加权并计算gradWeight，
 *           未传入weight时gradWeight为空Tensor；传入可选输入groupIndex时仅前realBs行被计算并写回。
 *
 * 公式（activateLeft=true 时 gate 为前半、up 为后半；false 时相反；w 为 weight 对应行标量，未传 weight 时 w=1）：
 *   t = tanh(gate / beta), s = sigmoid(gate), situ_a = beta * t * s
 *   up' = linearBeta * tanh(up / linearBeta)   （linearBeta > 0 时，否则 up' = up）
 *   grad_gate = gradY * up' * s * [(1 - t^2) + beta * t * (1 - s)] * w
 *   grad_up   = gradY * situ_a * (1 - tanh^2(up / linearBeta)) * w （linearBeta > 0 时，否则 grad_up = gradY * situ_a * w）
 *   grad_w[n] = sum_h(gradY * situ_a * up')   （不乘 w）
 *
 * @param [in] gradY: 上游梯度张量，dtype FLOAT/FLOAT16/BFLOAT16，ND，支持非连续；dim轴大小为x的一半，其余维度与x一致。
 * @param [in] x: 前向输入张量，dtype与gradY一致，ND，支持非连续；dim轴大小必须为偶数。
 * @param [in] weightOptional: 可选输入，前向的逐行权重标量，dtype FLOAT；元素个数须等于x在dim轴之前各维的乘积。可传nullptr。
 * @param [in] groupIndexOptional: 可选输入，分组token数，dtype INT64，1维非空；语义由groupListType指定。可传nullptr。
 * @param [in] dim: 沿x切分的维度，取值范围[-x.dim(), x.dim()-1]。
 * @param [in] beta: SiTU门控缩放系数，float，必须为有限非零值。
 * @param [in] linearBeta: up路径线性tanh缩放系数，float，必须为有限值；<=0时up路径不做变换。
 * @param [in] activateLeft: 切分x时gate是否为前半部分。
 * @param [in] groupListType: groupIndex语义，0=cumsum模式，1=count模式。
 * @param [out] gradXOut: 输入梯度输出张量，dtype与shape均与x一致；必须为连续Tensor，非连续返回ACLNN_ERR_PARAM_INVALID(161002)。
 * @param [out] gradWeightOut: weight梯度输出张量，dtype FLOAT；传入weight时shape与weight一致，未传入weight时须为空Tensor；
 * 必须为连续Tensor，非连续返回ACLNN_ERR_PARAM_INVALID(161002)。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSituGluGroupGradGetWorkspaceSize(const aclTensor* gradY, const aclTensor* x,
                                                            const aclTensor* weightOptional,
                                                            const aclTensor* groupIndexOptional, int64_t dim,
                                                            float beta, float linearBeta, bool activateLeft,
                                                            int64_t groupListType, const aclTensor* gradXOut,
                                                            const aclTensor* gradWeightOut, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor);

/**
 * @brief aclnnSituGluGroupGrad的第二段接口，用于执行计算。
 * @param [in] workspace: 在Device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSituGluGroupGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_GRAD_H_
