/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLNN_HADAMARD_DYNAMIC_QUANT_V3_H
#define ACLNN_HADAMARD_DYNAMIC_QUANT_V3_H

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnHadamardDynamicQuantV3的第一段接口，计算并获取workspace大小
 * @domain aclnn_ops_infer
 *
 * @param [in] x: npu，待哈达玛变换量化的输入张量，必选参数。
 * device侧的aclTensor，数据类型支持BFLOAT16。数据格式支持ND。
 * @param [in] sign_h: npu，哈达玛符号矩阵，必选参数，数据类型与x保持一致。
 * device侧的aclTensor，数据类型支持BFLOAT16。数据格式支持ND，数据布局由is_sign_h_nz解释。
 * @param [in] blockSize: 哈达玛块大小，即sign_h的边长。支持32、64、128，默认值为128。
 * @param [in] dstType: 输出y的数据类型，用于确定进行mxfp4还是mxfp8量化。支持FLOAT4_E2M1、FLOAT8_E4M3FN，默认值为FLOAT8_E4M3FN。
 * @param [in] isSignHNz: 表示sign_h的数据是否为NZ布局。默认值为true。
 * @param [out] yOut: 量化后的输出张量。
 * device侧的aclTensor，数据类型支持FLOAT4_E2M1、FLOAT8_E4M3FN。数据格式支持ND。
 * shape与x一致。
 * @param [out] scaleOut: 动态量化计算出的缩放系数。
 * device侧的aclTensor，数据类型支持FLOAT8_E8M0。数据格式支持ND。
 * shape为(*, CeilDiv(N,64), 2)。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus
aclnnHadamardDynamicQuantV3GetWorkspaceSize(const aclTensor* x, const aclTensor* signH, int64_t blockSize,
                                            int64_t dstType, bool isSignHNz, aclTensor* yOut, aclTensor* scaleOut,
                                            uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnHadamardDynamicQuantV3的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由aclnnHadamardDynamicQuantV3GetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。调用该接口后，executor不再可用
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnHadamardDynamicQuantV3(void* workspace, uint64_t workspaceSize,
                                                                              aclOpExecutor* executor,
                                                                              aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_HADAMARD_DYNAMIC_QUANT_V3_H
