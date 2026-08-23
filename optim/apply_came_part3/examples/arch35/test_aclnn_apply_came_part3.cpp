/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnnop/aclnn_apply_came_part3.h"

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK_RET(cond, returnExpr) \
    do {                            \
        if (!(cond)) {              \
            returnExpr;             \
        }                           \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (const auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

int PrintFloatTensor(const char* name, const std::vector<int64_t>& shape, const void* deviceAddr)
{
    std::vector<float> hostData(GetShapeSize(shape), 0.0F);
    const auto size = hostData.size() * sizeof(float);
    auto ret = aclrtMemcpy(hostData.data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s to host failed. ERROR: %d\n", name, ret); return ret);
    for (size_t i = 0; i < hostData.size(); ++i) {
        LOG_PRINT("%s[%zu] is: %f\n", name, i, hostData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    constexpr int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const std::vector<int64_t> matrixShape = {2, 3};
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> globalShapeTensorShape = {2};
    const std::vector<int64_t> rowOutputShape = {2};
    const std::vector<int64_t> colOutputShape = {3};

    const std::vector<float> uData = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> mInData(matrixShape[0] * matrixShape[1], 0.5F);
    const std::vector<float> epsData = {0.01F};
    const std::vector<float> beta1Data = {0.9F};
    const std::vector<float> clipThresholdData = {1.0F};
    const std::vector<float> sumSquareUData = {91.0F};
    const std::vector<int64_t> globalShapeData = {2, 3};
    const std::vector<float> mOutData(matrixShape[0] * matrixShape[1], 0.0F);
    const std::vector<float> sumURData(rowOutputShape[0], 0.0F);
    const std::vector<float> sumUCData(colOutputShape[0], 0.0F);
    const std::vector<float> sumURcData(1, 0.0F);

    void* uAddr = nullptr;
    void* mInAddr = nullptr;
    void* epsAddr = nullptr;
    void* beta1Addr = nullptr;
    void* clipThresholdAddr = nullptr;
    void* sumSquareUAddr = nullptr;
    void* globalShapeAddr = nullptr;
    void* mOutAddr = nullptr;
    void* sumURAddr = nullptr;
    void* sumUCAddr = nullptr;
    void* sumURcAddr = nullptr;
    aclTensor* u = nullptr;
    aclTensor* mIn = nullptr;
    aclTensor* eps = nullptr;
    aclTensor* beta1 = nullptr;
    aclTensor* clipThreshold = nullptr;
    aclTensor* sumSquareU = nullptr;
    aclTensor* globalShape = nullptr;
    aclTensor* mOut = nullptr;
    aclTensor* sumUR = nullptr;
    aclTensor* sumUC = nullptr;
    aclTensor* sumURc = nullptr;

    ret = CreateAclTensor(uData, matrixShape, &uAddr, ACL_FLOAT, &u);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mInData, matrixShape, &mInAddr, ACL_FLOAT, &mIn);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(epsData, scalarShape, &epsAddr, ACL_FLOAT, &eps);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta1Data, scalarShape, &beta1Addr, ACL_FLOAT, &beta1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(clipThresholdData, scalarShape, &clipThresholdAddr, ACL_FLOAT, &clipThreshold);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumSquareUData, scalarShape, &sumSquareUAddr, ACL_FLOAT, &sumSquareU);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(globalShapeData, globalShapeTensorShape, &globalShapeAddr, ACL_INT64, &globalShape);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mOutData, matrixShape, &mOutAddr, ACL_FLOAT, &mOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumURData, rowOutputShape, &sumURAddr, ACL_FLOAT, &sumUR);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumUCData, colOutputShape, &sumUCAddr, ACL_FLOAT, &sumUC);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumURcData, scalarShape, &sumURcAddr, ACL_FLOAT, &sumURc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    constexpr bool useFirstMoment = true;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnApplyCamePart3GetWorkspaceSize(u, mIn, eps, beta1, clipThreshold, sumSquareU, globalShape,
                                              useFirstMoment, mOut, sumUR, sumUC, sumURc, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyCamePart3GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnApplyCamePart3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyCamePart3 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    CHECK_RET(PrintFloatTensor("mOut", matrixShape, mOutAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumUR", rowOutputShape, sumURAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumUC", colOutputShape, sumUCAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumURc", scalarShape, sumURcAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);

    aclDestroyTensor(u);
    aclDestroyTensor(mIn);
    aclDestroyTensor(eps);
    aclDestroyTensor(beta1);
    aclDestroyTensor(clipThreshold);
    aclDestroyTensor(sumSquareU);
    aclDestroyTensor(globalShape);
    aclDestroyTensor(mOut);
    aclDestroyTensor(sumUR);
    aclDestroyTensor(sumUC);
    aclDestroyTensor(sumURc);
    aclrtFree(uAddr);
    aclrtFree(mInAddr);
    aclrtFree(epsAddr);
    aclrtFree(beta1Addr);
    aclrtFree(clipThresholdAddr);
    aclrtFree(sumSquareUAddr);
    aclrtFree(globalShapeAddr);
    aclrtFree(mOutAddr);
    aclrtFree(sumURAddr);
    aclrtFree(sumUCAddr);
    aclrtFree(sumURcAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SUCCESS;
}
