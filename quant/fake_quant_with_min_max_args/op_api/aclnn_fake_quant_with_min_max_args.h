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
 * \file aclnn_fake_quant_with_min_max_args.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_H_
#define OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnFakeQuantWithMinMaxArgs的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * 算子功能：
 *   对输入数据 x 进行 per-tensor 假量化（Fake Quantization）。先在 host 端基于 min/max/num_bits/narrow_range
 *   通过 Nudge 算法将量化范围调整为量化步长的整数倍，再在 kernel 端执行量化-反量化操作，最终返回输出 out。
 *   当输入 x 为 NaN 时，NaN 直通到输出 out。
 *
 * 计算图：
 * ```mermaid
 * graph LR
 *   A1[(x)] --> B1(l0op::Contiguous) --> C(l0op::FakeQuantWithMinMaxArgs)
 *   A2((min)) --> C(l0op::FakeQuantWithMinMaxArgs)
 *   A3((max)) --> C(l0op::FakeQuantWithMinMaxArgs)
 *   A4((numBits)) --> C(l0op::FakeQuantWithMinMaxArgs)
 *   A5((narrowRange)) --> C(l0op::FakeQuantWithMinMaxArgs)
 *   C(l0op::FakeQuantWithMinMaxArgs) --> D(l0op::ViewCopy) --> E[(out)]
 * ```
 *
 * @param [in] x:
 * Device侧的aclTensor，表示算子输入，对应公式中的 x。数据类型仅支持 FLOAT（FP32），支持非连续的 Tensor，数据格式支持 ND。
 * @param [in] min:
 * Host侧的浮点型可选属性指针，表示量化范围的最小值，必须小于 max。传入 nullptr 表示使用缺省值 -6.0f。
 * @param [in] max:
 * Host侧的浮点型可选属性指针，表示量化范围的最大值，必须大于 min。传入 nullptr 表示使用缺省值 6.0f。
 * @param [in] numBits:
 * Host侧的 int64 可选属性指针，表示量化位宽，取值范围 [2, 16]。传入 nullptr 表示使用缺省值 8。
 * @param [in] narrowRange:
 * Host侧的布尔型可选属性指针，表示是否使用窄量化范围（true: qMin=1; false: qMin=0）。传入 nullptr 表示使用缺省值 false。
 * @param [out] out:
 * Device侧的aclTensor，表示假量化的计算输出，对应公式中的 y。数据类型仅支持 FLOAT（FP32），shape 必须与 x 完全一致，数据格式支持 ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 *
 * 约束说明：
 *   - 仅支持 <term>Ascend 950PR/Ascend 950DT</term>（NpuArch DAV_3510）。
 *   - x 与 out 的数据类型仅支持 FLOAT32，shape 必须完全一致。
 *   - min 必须小于 max（指针为 nullptr 时分别取缺省值 -6.0f / 6.0f）。
 *   - num_bits 取值范围为 [2, 16]（指针为 nullptr 时取缺省值 8）。
 *
 * 使用示例：
 * @code
 *   // (1) 全部使用缺省值
 *   aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(x, nullptr, nullptr, nullptr, nullptr, out, &ws, &exe);
 *
 *   // (2) 显式指定所有属性
 *   float minVal = -3.0f, maxVal = 3.0f;
 *   int64_t nb = 4;
 *   bool nr = true;
 *   aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(x, &minVal, &maxVal, &nb, &nr, out, &ws, &exe);
 * @endcode
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(
    const aclTensor* x, const float* min, const float* max, const int64_t* numBits, const bool* narrowRange,
    aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnFakeQuantWithMinMaxArgs的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口
 * aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnFakeQuantWithMinMaxArgs(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_FAKE_QUANT_WITH_MIN_MAX_ARGS_H_
