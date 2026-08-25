/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_BLOCK_LSTM_H_
#define OP_API_INC_LEVEL2_ACLNN_BLOCK_LSTM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnBlockLstm的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 */
ACLNN_API aclnnStatus aclnnBlockLstmGetWorkspaceSize(
    const aclIntArray *seqLenMax,
    const aclTensor *x,
    const aclTensor *csPrev,
    const aclTensor *hPrev,
    const aclTensor *w,
    const aclTensor *wci,
    const aclTensor *wcf,
    const aclTensor *wco,
    const aclTensor *b,
    double forgetBias,
    double cellClip,
    bool usePeephole,
    char *gateOrderOptional,
    aclTensor *iOut,
    aclTensor *csOut,
    aclTensor *fOut,
    aclTensor *oOut,
    aclTensor *ciOut,
    aclTensor *coOut,
    aclTensor *hOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief aclnnBlockLstm的第二段接口，用于执行计算。
 */
ACLNN_API aclnnStatus aclnnBlockLstm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                     aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_BLOCK_LSTM_H_
