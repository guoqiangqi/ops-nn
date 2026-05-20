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
 * \file aclnn_fake_quant_with_min_max_args_gradient.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_GRADIENT_H_
#define OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_GRADIENT_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnFakeQuantWithMinMaxArgsGradient的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * 算子功能：
 *   FakeQuantWithMinMaxArgs 的反向梯度算子。在 host 端根据 (min, max, numBits, narrowRange) 完成
 *   nudge 预计算，得到 (nudgedMin, nudgedMax)；在 kernel 端构造 0/1 mask = 1[(nudgedMin <= x <= nudgedMax)]，
 *   并将 gradients 与该 mask 逐元素相乘得到 y。
 *
 * 计算公式：
 *   qMin = narrowRange ? 1 : 0
 *   qMax = 2^numBits - 1
 *   scale = (max - min) / (qMax - qMin)
 *   nudgedZeroPoint = clamp(round(qMin - min / scale), qMin, qMax)
 *   nudgedMin = (qMin - nudgedZeroPoint) * scale
 *   nudgedMax = (qMax - nudgedZeroPoint) * scale
 *   mask = 1 if nudgedMin <= x <= nudgedMax else 0
 *   y = gradients * mask
 *
 * 计算图：
 * ```mermaid
 * graph LR
 *   A1[(gradients)] --> B1(l0op::Contiguous) --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   A2[(x)]         --> B2(l0op::Contiguous) --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   A3((min))       --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   A4((max))       --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   A5((numBits))   --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   A6((narrowRange)) --> C(l0op::FakeQuantWithMinMaxArgsGradient)
 *   C --> D(l0op::ViewCopy) --> E[(out)]
 * ```
 *
 * @param [in] gradients:
 * Device侧的aclTensor，表示上游梯度，数据类型仅支持FLOAT32，shape需与x、out一致，支持非连续Tensor，数据格式支持ND。
 * @param [in] x:
 * Device侧的aclTensor，表示前向输入，用于构建mask，数据类型仅支持FLOAT32，shape需与gradients、out一致，支持非连续Tensor，数据格式支持ND。
 * @param [in] min:
 * Host侧的浮点型属性指针（可选），表示量化范围的最小值，必须小于max。传入 nullptr 表示使用默认值 -6.0f。
 * @param [in] max:
 * Host侧的浮点型属性指针（可选），表示量化范围的最大值，必须大于min。传入 nullptr 表示使用默认值 6.0f。
 * @param [in] numBits:
 * Host侧的整型属性指针（可选），表示量化位宽，取值范围 [2, 16]。传入 nullptr 表示使用默认值 8。
 * @param [in] narrowRange:
 * Host侧的布尔型属性指针（可选），表示是否使用窄量化范围（true: qMin=1; false: qMin=0）。传入 nullptr 表示使用默认值 false。
 * @param [out] out:
 * Device侧的aclTensor，输出梯度结果，数据类型仅支持FLOAT32，shape需与x一致，支持非连续Tensor，数据格式支持ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 *
 * 约束说明：
 *   - 仅支持 Ascend 950PR/Ascend 950DT。
 *   - gradients、x、out 数据类型必须均为 FLOAT32，shape 必须完全一致。
 *   - min 必须小于 max；numBits 取值范围 [2, 16]。
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize(
    const aclTensor* gradients, const aclTensor* x, const float* min, const float* max, const int64_t* numBits,
    const bool* narrowRange, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnFakeQuantWithMinMaxArgsGradient的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口
 *                            aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxArgsGradient(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_GRADIENT_H_
