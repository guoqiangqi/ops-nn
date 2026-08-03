/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "aclnnop/aclnn_bn3d_training_update.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> xShape = {2, 3, 4, 5};  // NCHW, C=3
    std::vector<int64_t> statShape = {3};        // per-channel stats shape (C,)

    void* xDeviceAddr = nullptr;
    void* sumDeviceAddr = nullptr;
    void* squareSumDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* meanDeviceAddr = nullptr;
    void* varianceDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* meanOutDeviceAddr = nullptr;
    void* varianceOutDeviceAddr = nullptr;
    void* batchMeanDeviceAddr = nullptr;
    void* batchVarianceDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* sum = nullptr;
    aclTensor* squareSum = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* offset = nullptr;
    aclTensor* meanRef = nullptr;
    aclTensor* varianceRef = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* meanOutOut = nullptr;
    aclTensor* varianceOutOut = nullptr;
    aclTensor* batchMeanOut = nullptr;
    aclTensor* batchVarianceOut = nullptr;

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t statShapeSize = GetShapeSize(statShape);

    // FP16 bit pattern: 0x3800 = 0.5
    std::vector<short> xHostData(xShapeSize, 0x3800);
    std::vector<float> sumHostData(statShapeSize, 8.0f);
    std::vector<float> squareSumHostData(statShapeSize, 16.0f);
    std::vector<float> scaleHostData(statShapeSize, 1.0f);
    std::vector<float> offsetHostData(statShapeSize, 0.0f);
    std::vector<float> meanHostData(statShapeSize, 0.0f);
    std::vector<float> varianceHostData(statShapeSize, 1.0f);

    std::vector<short> yHostData(xShapeSize, 0);
    std::vector<float> meanOutHostData(statShapeSize, 0.0f);
    std::vector<float> varianceOutHostData(statShapeSize, 0.0f);
    std::vector<float> batchMeanHostData(statShapeSize, 0.0f);
    std::vector<float> batchVarianceHostData(statShapeSize, 0.0f);

    double factor = 0.1;
    double epsilon = 1.0e-5;

    // 输入
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumHostData, statShape, &sumDeviceAddr, aclDataType::ACL_FLOAT, &sum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(squareSumHostData, statShape, &squareSumDeviceAddr, aclDataType::ACL_FLOAT, &squareSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, statShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, statShape, &offsetDeviceAddr, aclDataType::ACL_FLOAT, &offset);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(meanHostData, statShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &meanRef);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(varianceHostData, statShape, &varianceDeviceAddr, aclDataType::ACL_FLOAT, &varianceRef);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 输出
    ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(meanOutHostData, statShape, &meanOutDeviceAddr, aclDataType::ACL_FLOAT, &meanOutOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(varianceOutHostData, statShape, &varianceOutDeviceAddr, aclDataType::ACL_FLOAT,
                          &varianceOutOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(batchMeanHostData, statShape, &batchMeanDeviceAddr, aclDataType::ACL_FLOAT, &batchMeanOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(batchVarianceHostData, statShape, &batchVarianceDeviceAddr, aclDataType::ACL_FLOAT,
                          &batchVarianceOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnBn3dTrainingUpdate第一段接口
    ret = aclnnBn3dTrainingUpdateGetWorkspaceSize(x, sum, squareSum, scale, offset, meanRef, varianceRef, factor,
                                                  epsilon, yOut, meanOutOut, varianceOutOut, batchMeanOut,
                                                  batchVarianceOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    ret = aclnnBn3dTrainingUpdate(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBn3dTrainingUpdate failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    // 打印 y (FLOAT16)
    std::vector<aclFloat16> yRet(xShapeSize);
    ret = aclrtMemcpy(yRet.data(), xShapeSize * sizeof(aclFloat16), yDeviceAddr, xShapeSize * sizeof(aclFloat16),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("=== y (FLOAT16, {2,3,4,5}) ===\n");
    for (int64_t i = 0; i < xShapeSize; i++) {
        LOG_PRINT("y[%ld]: %f\n", i, aclFloat16ToFloat(yRet[i]));
    }

    // 打印 meanOut (FLOAT32)
    std::vector<float> meanOutRet(statShapeSize, 0);
    ret = aclrtMemcpy(meanOutRet.data(), statShapeSize * sizeof(float), meanOutDeviceAddr,
                      statShapeSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy meanOut failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("=== meanOut (FLOAT32, {3}) ===\n");
    for (int64_t i = 0; i < statShapeSize; i++) {
        LOG_PRINT("meanOut[%ld]: %f\n", i, meanOutRet[i]);
    }

    // 打印 varianceOut (FLOAT32)
    std::vector<float> varianceOutRet(statShapeSize, 0);
    ret = aclrtMemcpy(varianceOutRet.data(), statShapeSize * sizeof(float), varianceOutDeviceAddr,
                      statShapeSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy varianceOut failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("=== varianceOut (FLOAT32, {3}) ===\n");
    for (int64_t i = 0; i < statShapeSize; i++) {
        LOG_PRINT("varianceOut[%ld]: %f\n", i, varianceOutRet[i]);
    }

    // 打印 batchMean (FLOAT32)
    std::vector<float> batchMeanRet(statShapeSize, 0);
    ret = aclrtMemcpy(batchMeanRet.data(), statShapeSize * sizeof(float), batchMeanDeviceAddr,
                      statShapeSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy batchMean failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("=== batchMean (FLOAT32, {3}) ===\n");
    for (int64_t i = 0; i < statShapeSize; i++) {
        LOG_PRINT("batchMean[%ld]: %f\n", i, batchMeanRet[i]);
    }

    // 打印 batchVariance (FLOAT32)
    std::vector<float> batchVarianceRet(statShapeSize, 0);
    ret = aclrtMemcpy(batchVarianceRet.data(), statShapeSize * sizeof(float), batchVarianceDeviceAddr,
                      statShapeSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy batchVariance failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("=== batchVariance (FLOAT32, {3}) ===\n");
    for (int64_t i = 0; i < statShapeSize; i++) {
        LOG_PRINT("batchVariance[%ld]: %f\n", i, batchVarianceRet[i]);
    }

    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(x);
    aclDestroyTensor(sum);
    aclDestroyTensor(squareSum);
    aclDestroyTensor(scale);
    aclDestroyTensor(offset);
    aclDestroyTensor(meanRef);
    aclDestroyTensor(varianceRef);
    aclDestroyTensor(yOut);
    aclDestroyTensor(meanOutOut);
    aclDestroyTensor(varianceOutOut);
    aclDestroyTensor(batchMeanOut);
    aclDestroyTensor(batchVarianceOut);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(xDeviceAddr);
    aclrtFree(sumDeviceAddr);
    aclrtFree(squareSumDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(meanDeviceAddr);
    aclrtFree(varianceDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(meanOutDeviceAddr);
    aclrtFree(varianceOutDeviceAddr);
    aclrtFree(batchMeanDeviceAddr);
    aclrtFree(batchVarianceDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
