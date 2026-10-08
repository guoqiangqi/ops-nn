/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_GROUPED_SITU_MX_QUANT_H_
#define OP_API_INC_GROUPED_SITU_MX_QUANT_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnGroupedSituMxQuant的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：稀疏 SiTU 激活（gate/up 拆分，expert_tokens 决定有效行数）与
 * MXFP8(e4m3fn, group_size=32) 尾轴动态量化融合。对输入 x 的每行前半（gate）
 * 与后半（up）做 SiTU 激活，再按 32 元素组做 MX 动态量化，输出量化结果 y
 * （FP8_E4M3FN）与逐组 scale（E8M0，相邻两组交错的 [.., ceil(ceil(EPR/32)/2), 2] 布局）。
 * 仅 sum(expert_tokens)（钳位到总行数）之前的有效行被计算与写出。
 *
 * @param [in] x: npu device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16，
 * shape支持1-8维，最后一维为2*EPR（gate/up拼接，须为偶数；本算子要求EPR为256的
 * 倍数且不超过3072，即最后一维为512的倍数且不超过6144），不支持空Tensor，
 * 数据格式支持ND。
 * @param [in] expertTokens: npu device侧的aclTensor，各expert的token数，
 * 数据类型INT64，shape支持[E]，不支持空Tensor，数据格式支持ND。
 * @param [in] beta: host侧的double类型，SiTU激活gate分支的beta参数，必须大于0。默认1.0。
 * @param [in] alpha: host侧的double类型，SiTU激活up分支的alpha参数，必须大于0。默认1.0。
 * @param [in] highPrecision: host侧的bool类型，为false（默认）时激活结果按输入
 * dtype做round-to-input回写（与两小算子链npu_situ_and_mul_sparse ->
 * npu_dynamic_mx_quant位一致）；为true时保留fp32精度直至最终量化。
 * @param [out] yOut: npu device侧的aclTensor，量化输出，shape为x.shape[:-1]+[EPR]
 * （EPR=x.shape[-1]/2），数据类型FLOAT8_E4M3FN。
 * @param [out] mxScaleOut: npu device侧的aclTensor，MX量化的scale（E8M0格式），
 * shape为x.shape[:-1]+[ceil(ceil(EPR/32)/2), 2]，数据类型FLOAT8_E8M0。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnGroupedSituMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* expertTokens,
                                                              double beta, double alpha, bool highPrecision,
                                                              const aclTensor* yOut, const aclTensor* mxScaleOut,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnGroupedSituMxQuant的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，
 * 由第一段接口aclnnGroupedSituMxQuantGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnGroupedSituMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_GROUPED_SITU_MX_QUANT_H_
