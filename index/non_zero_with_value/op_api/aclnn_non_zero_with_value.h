/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_NON_ZERO_WITH_VALUE_H_
#define OP_API_INC_NON_ZERO_WITH_VALUE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnNonZeroWithValue的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 *
 * 算子功能：找出 2D 输入 x 的非零元素，静态 max-size 一次返回 value(值)/index(坐标主序 [2,numel])/count(个数)。
 * 输出按最坏情况(全非零)静态申请，有效长度由 count 给出。当前仅支持 <term>Ascend 950</term>(arch35)。
 *
 * @param [in] x: npu device侧的aclTensor，数据类型仅支持FLOAT，严格2D，数据格式支持ND。
 * @param [in] transpose: bool 属性，仅支持 true(坐标主序)。
 * @param [in] dtype: int64_t 属性，控制 index 输出 dtype，仅支持 int32(默认 DT_INT32=3)。
 * @param [out] valueOut: npu device侧的aclTensor，数据类型FLOAT，shape 为 [row*col]，数据格式支持ND。
 * @param [out] indexOut: npu device侧的aclTensor，数据类型INT32，shape 为 [2*row*col]，数据格式支持ND。
 * @param [out] countOut: npu device侧的aclTensor，数据类型INT32，shape 为 [1]，数据格式支持ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnNonZeroWithValueGetWorkspaceSize(const aclTensor* x, bool transpose, int64_t dtype,
                                                            aclTensor* valueOut, aclTensor* indexOut,
                                                            aclTensor* countOut, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor);

/**
 * @brief aclnnNonZeroWithValue的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnNonZeroWithValue(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_NON_ZERO_WITH_VALUE_H_
