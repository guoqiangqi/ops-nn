/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_DYNAMIC_DUAL_LEVEL_MX_QUANT_V2_H_
#define ACLNN_DYNAMIC_DUAL_LEVEL_MX_QUANT_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnDynamicDualLevelMxQuantV2的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * @param [in] x: npu device侧的aclTensor，数据类型支持FLOAT16、BF16，数据格式支持ND。
 * @param [in] smoothScaleOptional: 可选输入，npu device侧的aclTensor，数据类型与x一致，shape为[x最后一维]。
 * @param [in] roundModeOptional: host侧字符串，支持"rint"、"round"、"floor"，为空时默认"rint"。
 * @param [in] level0BlockSize: host侧int64，仅支持512。
 * @param [in] level1BlockSize: host侧int64，仅支持32。
 * @param [in] scaleAlg: host侧int64，level1_scale计算算法，支持0、1、2。
 * @param [in] dstTypeMax: host侧double，scaleAlg=2时使用，支持0或[6.0, 12.0]。
 * @param [in] yOut: 输出y，npu device侧的aclTensor，数据类型FLOAT4_E2M1，shape与x一致。
 * @param [in] level0ScaleOut: 输出level0_scale，npu device侧的aclTensor，数据类型FLOAT。
 * @param [in] level1ScaleOut: 输出level1_scale，npu device侧的aclTensor，数据类型FLOAT8_E8M0。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnDynamicDualLevelMxQuantV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* smoothScaleOptional, char* roundModeOptional, int64_t level0BlockSize,
    int64_t level1BlockSize, int64_t scaleAlg, double dstTypeMax, const aclTensor* yOut,
    const aclTensor* level0ScaleOut, const aclTensor* level1ScaleOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnDynamicDualLevelMxQuantV2的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
__attribute__((visibility("default"))) aclnnStatus aclnnDynamicDualLevelMxQuantV2(void* workspace,
                                                                                  uint64_t workspaceSize,
                                                                                  aclOpExecutor* executor,
                                                                                  aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_DYNAMIC_DUAL_LEVEL_MX_QUANT_V2_H_
