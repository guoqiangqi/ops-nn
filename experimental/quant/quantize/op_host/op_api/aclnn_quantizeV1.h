/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the repository root for the full text of the License.
 */

/**
 * \file aclnn_quantize.h
 * \brief Quantize算子ACLNN API接口声明 (V1版本)
 * 
 * \details 
 * 本文件定义了Quantize算子的ACLNN两段式API接口（V1版本，区别于quant/quantize）：
 * - aclnnQuantizeV1GetWorkspaceSize: 计算workspace大小并创建executor
 * - aclnnQuantizeV1: 执行量化计算
 * 
 * 作者: Ascend C Operator Development Team
 * 创建日期: 2025-01-01
 * 版本: v0.1.0
 */

#ifndef ACLNN_QUANTIZEV1_H
#define ACLNN_QUANTIZEV1_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \brief aclnnQuantizeV1的第一段接口，根据具体的计算流程，计算workspace大小。
 * 
 * \param [in] x 输入Tensor，npu device侧的aclTensor，数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND。
 * \param [in] scales 量化缩放因子，npu device侧的aclTensor，数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND。
 * \param [in] zeroPoints 量化零点，npu device侧的aclTensor，数据类型支持INT32、INT8、UINT8、BFLOAT16，数据格式支持ND，可选输入。
 * \param [in] dtype 量化输出的数据类型，aclDataType类型，数据类型支持INT8、UINT8、INT32，数据格式支持ND。
 * \param [in] axis 需要进行量化的轴，指定的轴不能超过输入x的维度数。
 * \param [out] out 输出Tensor，npu device侧的aclTensor，数据类型由dtype指定，数据格式支持ND。
 * \param [out] workspaceSize 返回用户需要在npu device侧申请的workspace大小。
 * \param [out] executor 返回op执行器，包含算子计算流程。
 * \return aclnnStatus 返回状态码。
 */
ACLNN_API aclnnStatus aclnnQuantizeV1GetWorkspaceSize(const aclTensor* x, const aclTensor* scales,
    const aclTensor* zeroPoints, aclDataType dtype, int32_t axis, aclTensor* out, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * \brief aclnnQuantizeV1的第二段接口，用于执行量化计算。
 * 
 * \param [in] workspace 在npu device侧申请的workspace内存地址。
 * \param [in] workspaceSize 在npu device侧申请的workspace大小，由aclnnQuantizeV1GetWorkspaceSize获取。
 * \param [in] executor op执行器，包含算子计算流程。
 * \param [in] stream acl stream流。
 * \return aclnnStatus 返回状态码。
 */
ACLNN_API aclnnStatus aclnnQuantizeV1(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_QUANTIZEV1_H