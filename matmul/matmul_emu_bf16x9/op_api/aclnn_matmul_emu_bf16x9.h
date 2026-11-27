/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_MATMUL_EMU_BF16X9_H
#define OP_API_INC_ACLNN_MATMUL_EMU_BF16X9_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief matmulEmuBf16x9算子的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 算子功能：使用 9 次 BF16 GEMM（fp32 拆 3 路 bf16 分量）模拟 FP32 精度矩阵乘法。
 * 计算公式：y = x × w + bias （全 FP32 语义，AIV split -> AIC 9-mmad -> AIV merge）
 *
 * 转置属性 transpose_x / transpose_w 由调用方在传入前对 tensor 做 permute 处理，
 * aclnn 接口本身不接收转置属性（自动按最后两维转置视图检测）。
 *
 * @param [in] x             激活矩阵，FP32，逻辑 [M,K]。
 * @param [in] w             权重矩阵，FP32，逻辑 [K,N]。
 * @param [in] bias          可选偏置，FP32，元素数等于 N（[N] 或 [1,N]），可为空指针。
 * @param [out] y            输出矩阵，FP32，shape为[M,N]。
 * @param [out] workspaceSize 返回用户需要在Device侧申请的workspace大小。
 * @param [out] executor     返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMatmulEmuBf16x9GetWorkspaceSize(const aclTensor* x, const aclTensor* w,
                                                           const aclTensor* bias, const aclTensor* y,
                                                           uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief matmulEmuBf16x9算子的第二段接口，用于执行计算。
 * @param [in] workspace     在Device侧申请的workspace内存地址。
 * @param [in] workspaceSize 在Device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor      op执行器，包含了算子计算流程。
 * @param [in] stream        指定执行任务的Stream。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMatmulEmuBf16x9(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_MATMUL_EMU_BF16X9_H
