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
 * \file aclnn_dynamic_gru_v2_hidden_v2.h
 * \brief aclnnDynamicGRUV2HiddenV2 两段式接口声明。
 */

#ifndef ACLNN_DYNAMIC_GRU_V2_HIDDEN_V2_H_
#define ACLNN_DYNAMIC_GRU_V2_HIDDEN_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnDynamicGRUV2HiddenV2的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * 算子功能：计算 DynamicGRUV2 的隐层半段。调用方预先算好输入侧门控 x_weight_input = x·W_ih + b_ih，
 * 本算子沿时间维串行递推隐层贡献 W_hn·h + b_hn、三个门控与新隐状态。
 *
 * @param [in] xWeightInput 输入侧门控预激活，shape 为 (T, B, 3H)，数据类型支持 FLOAT32。
 * @param [in] weightHidden 隐层权重（K×N 布局），shape 为 (H, 3H)，数据类型支持 FLOAT32、FLOAT16。
 * @param [in] biasHiddenOptional 隐层偏置，shape 为 (3H,)，数据类型与 weightHidden 一致，可选。
 * @param [in] seqLengthOptional 变长序列：INT32 长度表 (B,) 或 FLOAT16 逐元素掩码 (T, B, H)，可选。
 * @param [in] initHOptional 初始隐状态，shape 为 (1, B, H) 或 (B, H)，可选。
 * @param [in] direction 方向，"UNIDIRECTIONAL" 或 "REDIRECTIONAL"。
 * @param [in] cellDepth 必须为 1。
 * @param [in] keepProb 必须为 1.0。
 * @param [in] cellClip 必须为 -1.0。
 * @param [in] numProj 必须为 0。
 * @param [in] timeMajor 必须为 true。
 * @param [in] activation 仅支持 "tanh"。
 * @param [in] gateOrder 门序，"zrh" 或 "rzh"。
 * @param [in] resetAfter 必须为 true。
 * @param [in] isTraining 训练模式；为 false 时不写入四个门控输出。
 * @param [out] yOut 每个时间步的隐状态，shape 为 (T, B, H)。
 * @param [out] outputHOut 与 yOut 相同，shape 为 (T, B, H)。
 * @param [out] updateOut 更新门激活值，shape 为 (T, B, H)。
 * @param [out] resetOut 重置门激活值，shape 为 (T, B, H)。
 * @param [out] newOut 候选隐状态，shape 为 (T, B, H)。
 * @param [out] hiddenNewOut 隐层新门（含 bias），shape 为 (T, B, H)。
 * @param [out] workspaceSize 返回需要在 Device 侧申请的 workspace 大小。
 * @param [out] executor 返回 op 执行器，包含算子计算流程。
 * @return aclnnStatus 返回状态码。
 */
ACLNN_API aclnnStatus aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(
    const aclTensor* xWeightInput, const aclTensor* weightHidden, const aclTensor* biasHiddenOptional,
    const aclTensor* seqLengthOptional, const aclTensor* initHOptional, const char* direction, int64_t cellDepth,
    double keepProb, double cellClip, int64_t numProj, bool timeMajor, const char* activation, const char* gateOrder,
    bool resetAfter, bool isTraining, aclTensor* yOut, aclTensor* outputHOut, aclTensor* updateOut, aclTensor* resetOut,
    aclTensor* newOut, aclTensor* hiddenNewOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnDynamicGRUV2HiddenV2的第二段接口，用于执行计算。
 * @domain aclnn_ops_train
 *
 * @param [in] workspace 在 Device 侧申请的 workspace 内存地址。
 * @param [in] workspaceSize 在 Device 侧申请的 workspace 大小，需与第一段接口返回一致。
 * @param [in] executor op 执行器，包含了算子计算流程。
 * @param [in] stream 指定执行任务的 Stream。
 * @return aclnnStatus 返回状态码。
 */
ACLNN_API aclnnStatus aclnnDynamicGRUV2HiddenV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_DYNAMIC_GRU_V2_HIDDEN_V2_H_
