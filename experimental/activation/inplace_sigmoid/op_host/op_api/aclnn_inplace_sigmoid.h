/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_ACLNN_INPLACE_SIGMOID_H_
#define OP_API_INC_ACLNN_INPLACE_SIGMOID_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnInplaceSigmoid first-stage API. It checks parameters, builds the execution flow,
 * and returns required workspace size.
 *
 * @param [in,out] selfRef: device-side aclTensor. Supported dtypes: FLOAT, FLOAT16, BFLOAT16,
 * INT16, INT8 and UINT8. The result is written back to the same tensor.
 * @param [out] workspaceSize: workspace size to be allocated on device.
 * @param [out] executor: op executor containing the calculation flow.
 * @return aclnnStatus.
 */
ACLNN_API aclnnStatus aclnnInplaceSigmoidGetWorkspaceSize(aclTensor *selfRef, uint64_t *workspaceSize,
                                                          aclOpExecutor **executor);

/**
 * @brief aclnnInplaceSigmoid second-stage API. It executes the flow returned by the first-stage API.
 *
 * @param [in] workspace: device workspace address.
 * @param [in] workspaceSize: workspace size returned by aclnnInplaceSigmoidGetWorkspaceSize.
 * @param [in] executor: op executor returned by aclnnInplaceSigmoidGetWorkspaceSize.
 * @param [in] stream: acl stream.
 * @return aclnnStatus.
 */
ACLNN_API aclnnStatus aclnnInplaceSigmoid(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                          const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ACLNN_INPLACE_SIGMOID_H_
