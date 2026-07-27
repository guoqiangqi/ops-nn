/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_IN_TRAINING_REDUCE_V2_H_
#define OP_API_INC_IN_TRAINING_REDUCE_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnInTrainingReduceV2 的第一段接口，根据具体的计算流程，计算 workspace 大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：InstanceNorm 训练前向 reduce —— 对每个 (N, C) 实例在其空间轴上求和与平方和，
 *           保留 N、C（区别于 BatchNorm 沿 N 规约）。与下游 INTrainingUpdateV2 配对使用。
 * 计算公式（以 4D NCHW 为例，5D NCDHW 规约 D,H,W 同理）：
 * $$
 * sum_{(n,c)} = \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,h,w)}
 * $$
 * $$
 * squareSum_{(n,c)} = \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,h,w)}^2
 * $$
 * 输出为原始和（不除 R、不做仿射）；fp16/bf16 输入全程提升 fp32 计算与累加，输出恒 fp32。
 *
 * @param [in] x: npu device 侧的 aclTensor，数据类型支持 FLOAT、FLOAT16、BFLOAT16。
 *   format 支持 NCHW（4D）/ NCDHW（5D）；支持非连续的 Tensor。
 * @param [out] sum: npu device 侧的 aclTensor，数据类型恒 FLOAT，format ND，
 *   shape 为 [N, C, 1, 1]（4D）或 [N, C, 1, 1, 1]（5D）。
 * @param [out] squareSum: npu device 侧的 aclTensor，数据类型恒 FLOAT，format ND，shape 同 sum。
 * @param [out] workspaceSize: 返回用户需要在 npu device 侧申请的 workspace 大小。
 * @param [out] executor: 返回 op 执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnInTrainingReduceV2GetWorkspaceSize(const aclTensor* x, aclTensor* sum, aclTensor* squareSum,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnInTrainingReduceV2 的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在 npu device 侧申请的 workspace 内存起址。
 * @param [in] workspaceSize: 在 npu device 侧申请的 workspace 大小，
 *   由第一段接口 aclnnInTrainingReduceV2GetWorkspaceSize 获取。
 * @param [in] executor: op 执行器，包含了算子计算流程。
 * @param [in] stream: 指定执行任务的 AscendCL Stream 流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnInTrainingReduceV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream);
#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_IN_TRAINING_REDUCE_V2_H_
