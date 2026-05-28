/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_op.h"

extern aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor *gradY,
    const aclTensor *x,
    const aclTensor *topkWeight,
    const aclTensor *yOrigin,
    const aclTensor *groupIndex,
    float clampValue,
    aclTensor *gradX,
    aclTensor *gradWeight,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

extern aclnnStatus aclnnSwigluGroupQuantGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

int32_t CheckAclnnCall(aclnnStatus status) {
    if (status != ACLNN_SUCCESS) {
        std::cout << "aclnn call failed, status: " << status << std::endl;
        return -1;
    }
    return 0;
}

int main() {
    aclError aclRet = aclInit(nullptr);
    if (aclRet != ACL_SUCCESS) {
        std::cout << "aclInit failed, ret: " << aclRet << std::endl;
        return -1;
    }

    aclRet = aclrtSetDevice(0);
    if (aclRet != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed, ret: " << aclRet << std::endl;
        aclFinalize();
        return -1;
    }

    aclrtStream stream;
    aclRet = aclrtCreateStream(&stream);
    if (aclRet != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed, ret: " << aclRet << std::endl;
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    int64_t tokens = 128;
    int64_t dimH = 512;
    int64_t dim2H = 1024;
    float clampValue = 0.0f;

    std::vector<int64_t> gradYShape = {tokens, dimH};
    std::vector<int64_t> xShape = {tokens, dim2H};
    std::vector<int64_t> gradXShape = {tokens, dim2H};

    aclTensorDesc *gradYDesc = aclCreateTensorDesc(ACL_FLOAT16, gradYShape.size(), gradYShape.data(), ACL_FORMAT_ND);
    aclTensorDesc *xDesc = aclCreateTensorDesc(ACL_FLOAT16, xShape.size(), xShape.data(), ACL_FORMAT_ND);
    aclTensorDesc *gradXDesc = aclCreateTensorDesc(ACL_FLOAT16, gradXShape.size(), gradXShape.data(), ACL_FORMAT_ND);

    size_t gradYDataSize = tokens * dimH * sizeof(aclFloat16);
    size_t xDataSize = tokens * dim2H * sizeof(aclFloat16);
    size_t gradXDataSize = tokens * dim2H * sizeof(aclFloat16);

    void *gradYDeviceAddr = nullptr;
    void *xDeviceAddr = nullptr;
    void *gradXDeviceAddr = nullptr;

    aclRet = aclrtMalloc(&gradYDeviceAddr, gradYDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclRet = aclrtMalloc(&xDeviceAddr, xDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclRet = aclrtMalloc(&gradXDeviceAddr, gradXDataSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclDataBuffer *gradYDataBuffer = aclCreateDataBuffer(gradYDeviceAddr, gradYDataSize);
    aclDataBuffer *xDataBuffer = aclCreateDataBuffer(xDeviceAddr, xDataSize);
    aclDataBuffer *gradXDataBuffer = aclCreateDataBuffer(gradXDeviceAddr, gradXDataSize);

    aclTensor *gradYTensor = aclCreateTensor(gradYDesc, gradYDataBuffer);
    aclTensor *xTensor = aclCreateTensor(xDesc, xDataBuffer);
    aclTensor *gradXTensor = aclCreateTensor(gradXDesc, gradXDataBuffer);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;

    aclnnStatus ret = aclnnSwigluGroupQuantGradGetWorkspaceSize(
        gradYTensor, xTensor, nullptr, nullptr, nullptr,
        clampValue, gradXTensor, nullptr,
        &workspaceSize, &executor);

    if (CheckAclnnCall(ret) != 0) {
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclRet = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (aclRet != ACL_SUCCESS) {
            std::cout << "aclrtMalloc workspace failed" << std::endl;
            aclrtDestroyStream(stream);
            aclrtResetDevice(0);
            aclFinalize();
            return -1;
        }
    }

    ret = aclnnSwigluGroupQuantGrad(workspaceAddr, workspaceSize, executor, stream);
    if (CheckAclnnCall(ret) != 0) {
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_SUCCESS) {
        std::cout << "aclrtSynchronizeStream failed" << std::endl;
    }

    std::cout << "aclnnSwigluGroupQuantGrad executed successfully" << std::endl;

    aclDestroyTensor(gradYTensor);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(gradXTensor);
    aclDestroyDataBuffer(gradYDataBuffer);
    aclDestroyDataBuffer(xDataBuffer);
    aclDestroyDataBuffer(gradXDataBuffer);
    aclDestroyTensorDesc(gradYDesc);
    aclDestroyTensorDesc(xDesc);
    aclDestroyTensorDesc(gradXDesc);
    aclrtFree(gradYDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(gradXDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}