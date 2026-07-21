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
 * \file fused_adamw_aclnn_api.cpp
 * \brief
 */
#include "aclnn_fused_adamw.h"
#include "op_device/op_api_common.h"
#include "op_api/op_api_common.h"
#include "log/log.h"

#define CHECK_INPUT_TENSOR(tensor)                                                                     \
    do {                                                                                               \
        if (tensor == nullptr) {                                                                       \
            OP_LOGE(OP_LOGGER_NAME, "input tensor is nullptr, tensor name: %s", #tensor);              \
            return ACLNN_ERR_PARAM_NULLPTR;                                                            \
        }                                                                                              \
    } while (0)

#define CHECK_OUTPUT_TENSOR(tensor)                                                                    \
    do {                                                                                               \
        if (tensor == nullptr) {                                                                       \
            OP_LOGE(OP_LOGGER_NAME, "output tensor is nullptr, tensor name: %s", #tensor);             \
            return ACLNN_ERR_PARAM_NULLPTR;                                                            \
        }                                                                                              \
    } while (0)

aclnnStatus aclnnFusedAdamWGetWorkspaceSize(const aclTensorList* params, const aclTensorList* grads,
                                            const aclTensorList* expAvgs, const aclTensorList* expAvgSqs,
                                            const aclTensorList* maxExpAvgSqs, const aclTensorList* stateSteps,
                                            const aclTensor* gradScale, double lr, double beta1, double beta2,
                                            double weightDecay, double eps, bool amsgrad, bool maximize,
                                            const aclTensorList* paramsRef, const aclTensorList* gradsRef,
                                            const aclTensorList* expAvgsRef, const aclTensorList* expAvgSqsRef,
                                            const aclTensorList* maxExpAvgSqsRef, uint64_t* workspaceSize,
                                            aclOpExecutor** executor)
{
    CHECK_INPUT_TENSOR(params);
    CHECK_INPUT_TENSOR(grads);
    CHECK_INPUT_TENSOR(expAvgs);
    CHECK_INPUT_TENSOR(expAvgSqs);
    CHECK_INPUT_TENSOR(stateSteps);
    CHECK_OUTPUT_TENSOR(paramsRef);
    CHECK_OUTPUT_TENSOR(gradsRef);
    CHECK_OUTPUT_TENSOR(expAvgsRef);
    CHECK_OUTPUT_TENSOR(expAvgSqsRef);

    auto status = aclnnTensorListCheck(params);
    CHECK_ACL_RETURN_STATUS(status);
    status = aclnnTensorListCheck(grads);
    CHECK_ACL_RETURN_STATUS(status);
    status = aclnnTensorListCheck(expAvgs);
    CHECK_ACL_RETURN_STATUS(status);
    status = aclnnTensorListCheck(expAvgSqs);
    CHECK_ACL_RETURN_STATUS(status);
    status = aclnnTensorListCheck(stateSteps);

    auto ret = OpApiTensorList::GetTensorListSize(params);
    uint64_t tensorNum = static_cast<uint64_t>(ret.first);
    if (ret.second != ACLNN_SUCCESS) {
        return ret.second;
    }

    // 检查tensor数量是否一致
    auto checkTensorListSize = [](const aclTensorList* tl, uint64_t expectedNum) -> aclnnStatus {
        auto ret = OpApiTensorList::GetTensorListSize(tl);
        if (ret.second != ACLNN_SUCCESS) {
            return ret.second;
        }
        if (static_cast<uint64_t>(ret.first) != expectedNum) {
            OP_LOGE(OP_LOGGER_NAME, "tensor list size mismatch, expected: %lu, got: %lu", expectedNum, ret.first);
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    };

    status = checkTensorListSize(grads, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(expAvgs, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(expAvgSqs, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(stateSteps, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(paramsRef, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(expAvgsRef, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);
    status = checkTensorListSize(expAvgSqsRef, tensorNum);
    CHECK_ACL_RETURN_STATUS(status);

    if (amsgrad) {
        CHECK_INPUT_TENSOR(maxExpAvgSqs);
        CHECK_OUTPUT_TENSOR(maxExpAvgSqsRef);
        status = checkTensorListSize(maxExpAvgSqs, tensorNum);
        CHECK_ACL_RETURN_STATUS(status);
        status = checkTensorListSize(maxExpAvgSqsRef, tensorNum);
        CHECK_ACL_RETURN_STATUS(status);
    }

    uint64_t operatorAttrNum = 7;
    uint64_t inputNum = 7;
    uint64_t outputNum = 5;
    uint64_t numInputTensorLists = amsgrad ? 6 : 5;
    uint64_t numOutputTensorLists = amsgrad ? 5 : 4;

    auto retStatus = aclOpApiFusedAdamw(params, grads, expAvgs, expAvgSqs, maxExpAvgSqs, stateSteps, gradScale,
                                        numInputTensorLists, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize,
                                        operatorAttrNum, paramsRef, gradsRef, expAvgsRef, expAvgSqsRef,
                                        maxExpAvgSqsRef, numOutputTensorLists, inputNum, outputNum, workspaceSize,
                                        executor);
    return retStatus;
}

aclnnStatus aclnnFusedAdamW(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    auto retStatus = aclOpApiFusedAdamw(workspace, workspaceSize, executor, stream);
    return retStatus;
}