/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_CRYPTO_H_
#define OP_API_INC_CRYPTO_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnCryptoworkspace
 * @domain aclnn_ops_infer
 *
 * AES-GCM
 *
 * @param [in] key: npu deviceaclTensorshape(keyLen, )INT8ND
 * @param [in] input: npu deviceaclTensorshape(inputLen, )INT8ND
 * @param [in] output: npu deviceaclTensorbuffershape(inputLen, )INT8ND
 * @param [in] iv: npu deviceaclTensorIVINT8ND
 * @param [in] opConfig: npu deviceconst aclTensor* opConfig/
 * @param [in] tag: npu deviceaclTensorGCMTagINT8ND
 * @param [in] aad: npu deviceaclTensorAADAdditional Authenticated DataINT8ND
 * @param [out] y: npu deviceaclTensorINT8ND
 * @param [out] workspaceSize: npu deviceworkspace
 * @param [out] executor: op
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnCryptoGetWorkspaceSize(
    const aclTensor* key, const aclTensor* input, aclTensor* output, const aclTensor* iv, const aclTensor* opConfig,
    aclTensor* tag, aclTensor* aad, aclTensor* y, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnCrypto
 *
 * @param [in] workspace: npu deviceworkspace
 * @param [in] workspaceSize: npu deviceworkspaceaclnnCryptoGetWorkspaceSize
 * @param [in] executor: op
 * @param [in] stream: acl stream
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnCrypto(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif // OP_API_INC_CRYPTO_H_