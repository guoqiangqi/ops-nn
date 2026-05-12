/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLNN_ROTATE_QUANT_H
#define ACLNN_ROTATE_QUANT_H

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnRotateQuant的第一段接口，计算并获取workspace大小
 * @domain aclnn_ops_infer
 *
 * @param [in] x: npu，待旋转量化的输入张量，必选参数。
 * device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16。
 * 支持非连续的Tensor，数据格式支持ND。
 * @param [in] rotation: npu, 旋转矩阵，必选参数，数据类型与x保持一致。
 * device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16。
 * 支持非连续的Tensor，数据格式支持ND。
 * @param [in] alpha: clamp需要限制的范围的缩放系数，可选参数。
 * device侧的aclTensor，shape为(1,)，数据类型与x保持一致。
 * 如果为空或值为0.0，不做clamp处理。
 * @param [in] axis: 表示量化发生的轴（reduce轴）。
 * 取值范围[-2, 1]，默认值为-1。
 * @param [in] round_mode: 表示数据转换的模式。
 * 支持"rint"、"round_down"、"round_up"、"floor"、"ceil"，默认值为"rint"。
 * @param [in] scale_alg: 表示scale的计算算法。
 * 默认值为0，支持取值0、1、2。在mxfp4场景中只支持0和2。
 * @param [in] dst_type_max: 表示量化目标类型的最大值。
 * 取值范围0.0或6.0~12.0。取值为0.0表示Amax为量化结果数据类型的最大值；
 * 取值为6.0~12.0表示Amax为传入值。
 * @param [in] trans: 表示输出y是否转置。
 * 默认值为false，为true时输出y进行转置。
 * @param [out] yOut: 量化后的输出张量。
 * device侧的aclTensor，数据类型支持FLOAT4_E2M1，数据格式支持ND。
 * 当trans为false时，shape为(M, N)；当trans为true时，shape为(N, M)。
 * @param [out] scaleOut: 动态量化计算出的缩放系数。
 * device侧的aclTensor，数据类型支持FLOAT8_E8M0，数据格式支持ND。
 * shape为(M,)。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnRotateQuantGetWorkspaceSize(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* alpha, int64_t* axis,
    char* round_mode, int64_t* scale_alg, float* dst_type_max, bool* trans,
    aclTensor* yOut, aclTensor* scaleOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnRotateQuant的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由aclnnRotateQuantGetWorkspaceSize获取。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。调用该接口后，executor不再可用
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus
aclnnRotateQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_ROTATE_QUANT_H_
