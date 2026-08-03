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
 * \file aclnn_bn3d_training_update.h
 * \brief
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_BN3D_TRAINING_UPDATE_H_
#define OP_API_INC_LEVEL2_ACLNN_BN3D_TRAINING_UPDATE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnBn3dTrainingUpdate的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 * 算子功能：
 * 根据输入x、统计量（sum、squareSum）与running统计量（mean、variance），结合scale/offset做归一化，
 * 输出归一化结果y，同时更新running统计量（mean_out、variance_out）并输出本次batch统计量（batch_mean、batch_variance）。
 * @param [in] x: npu device侧的aclTensor，数据类型支持FLOAT16，FLOAT32，BFLOAT16。支持非连续的Tensor，数据格式支持ND。
 * @param [in] sum: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] squareSum: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] scale: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] offset: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] mean: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] variance: npu device侧的aclTensor，数据类型支持FLOAT32。支持非连续的Tensor，数据格式支持ND。
 * @param [in] factor: EMA更新系数，数据类型为DOUBLE。
 * @param [in] epsilon: 归一化分母修正项，数据类型为DOUBLE。
 * @param [out] yOut: npu device侧的aclTensor，数据类型与x一致。数据格式支持ND。
 * @param [out] meanOutOut: npu device侧的aclTensor，数据类型支持FLOAT32。数据格式支持ND。
 * @param [out] varianceOutOut: npu device侧的aclTensor，数据类型支持FLOAT32。数据格式支持ND。
 * @param [out] batchMeanOut: npu device侧的aclTensor，数据类型支持FLOAT32。数据格式支持ND。
 * @param [out] batchVarianceOut: npu device侧的aclTensor，数据类型支持FLOAT32。数据格式支持ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnBn3dTrainingUpdateGetWorkspaceSize(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* scale,
    const aclTensor* offset, const aclTensor* mean, const aclTensor* variance, double factor, double epsilon,
    const aclTensor* yOut, const aclTensor* meanOutOut, const aclTensor* varianceOutOut,
    const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnBn3dTrainingUpdate的第二段接口，用于执行计算。
 * @domain aclnn_ops_infer
 * 算子功能：
 * 根据输入x、统计量（sum、squareSum）与running统计量（mean、variance），结合scale/offset做归一化，
 * 输出归一化结果y，同时更新running统计量（mean_out、variance_out）并输出本次batch统计量（batch_mean、batch_variance）。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnBn3dTrainingUpdateGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnBn3dTrainingUpdate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_BN3D_TRAINING_UPDATE_H_
