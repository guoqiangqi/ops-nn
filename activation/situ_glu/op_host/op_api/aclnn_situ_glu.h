/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_SITU_GLU_H_
#define OP_API_INC_LEVEL2_ACLNN_SITU_GLU_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * 算子功能：SiTU门控线性单元（SiTU Gated Linear Unit）激活函数（V1 兼容接口，与增强前签名一致）。
 *
 * 对输入张量x沿dim对半切分为门控（gate）与上路径（up）两半，按SiTU公式计算输出：
 * y = beta * tanh(gate / beta) * sigmoid(gate) * up'，其中linearBeta>0时
 * up' = linearBeta * tanh(up / linearBeta)，否则up透传。
 *
 * @param [in] x: 输入张量，数据类型支持FLOAT、FLOAT16、BFLOAT16，支持1-8维，dim轴必须为偶数，支持非连续。
 * @param [in] dim: 切分维度序号，取值范围[-x.dim(), x.dim()-1]。
 * @param [in] beta: SiTU门控部分的缩放系数。
 * @param [in] linearBeta: up路径线性tanh的缩放系数，小于等于0时up路径不进行变换。
 * @param [in] activateLeft: 切分x时gate是否为前半部分，true表示gate为前半、up为后半。
 * @param [out] out: 输出张量，数据类型与x一致，shape在dim轴上为x的一半，其他维度与x一致。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 */
ACLNN_API aclnnStatus aclnnSituGluGetWorkspaceSize(const aclTensor* x, int64_t dim, double beta, double linearBeta,
                                                   bool activateLeft, const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor);

/**
 * 算子功能：SiTU门控线性单元激活函数（V2 接口，新增可选输入 weight/group_index 与属性 highPrecision，
 * 可选输入与属性仅在 Ascend 950PR/950DT 系列产品上支持）。
 *
 * 在V1语义基础上：传入weightOptional时对每一行（dim轴之前各维的索引）逐行乘对应标量；
 * 传入groupIndexOptional时仅前min(sum(groupIndex), 行数)行参与计算并写出；
 * highPrecision为false时激活分支的中间结果先舍入到输入数据类型再参与最终乘（x为FLOAT时与true等价）。
 *
 * @param [in] x: 输入张量，数据类型支持FLOAT、FLOAT16、BFLOAT16，支持1-8维，dim轴必须为偶数，支持非连续。
 * @param [in] weightOptional: 可选输入，逐行权重标量，数据类型FLOAT，元素个数等于x在dim轴之前各维的乘积，
 * 不传时置nullptr。
 * @param [in] groupIndexOptional: 可选输入，count模式的分组token数，数据类型INT64，必须为1维非空张量，
 * 不传时置nullptr。
 * @param [in] dim: 切分维度序号，取值范围[-x.dim(), x.dim()-1]。
 * @param [in] beta: SiTU门控部分的缩放系数。
 * @param [in] linearBeta: up路径线性tanh的缩放系数，小于等于0时up路径不进行变换。
 * @param [in] activateLeft: 切分x时gate是否为前半部分，true表示gate为前半、up为后半。
 * @param [in] highPrecision: 是否启用高精度计算路径，默认true。
 * @param [out] out: 输出张量，数据类型与x一致，shape在dim轴上为x的一半，其他维度与x一致。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 */
ACLNN_API aclnnStatus aclnnSituGluV2GetWorkspaceSize(const aclTensor* x, const aclTensor* weightOptional,
                                                     const aclTensor* groupIndexOptional, int64_t dim, double beta,
                                                     double linearBeta, bool activateLeft, bool highPrecision,
                                                     const aclTensor* out, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor);

/**
 * aclnnSituGlu 第二段接口，执行算子计算。
 * @param [in] workspace: 在Device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口aclnnSituGluGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 */
ACLNN_API aclnnStatus aclnnSituGlu(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream);

/**
 * aclnnSituGluV2 第二段接口，执行算子计算。
 * @param [in] workspace: 在Device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口aclnnSituGluV2GetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 */
ACLNN_API aclnnStatus aclnnSituGluV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SITU_GLU_H_
