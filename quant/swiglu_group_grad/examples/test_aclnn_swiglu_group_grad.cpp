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
 * \file test_aclnn_swiglu_group_grad.cpp
 * \brief aclnn test demo for SwigluGroupGrad operator
 */

#include <iostream>
#include <vector>
#include <limits>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_grad.h"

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
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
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
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

float Bf16ToFloat(uint16_t bf16)
{
    uint16_t sign = (bf16 >> 15) & 0x1;
    uint16_t exp = (bf16 >> 7) & 0xFF;
    uint16_t mant = bf16 & 0x7F;

    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.0f : 0.0f;
        } else {
            return (sign ? -1.0f : 1.0f) * (float)mant * (1.0f / (1 << 7) / std::ldexp(1.0, 126));
        }
    } else if (exp == 255) {
        if (mant == 0) {
            return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        } else {
            return std::numeric_limits<float>::quiet_NaN();
        }
    } else {
        float f_exp = (float)(exp - 127);
        float f_mant = (float)mant / (1 << 7);
        float f = (sign ? -1.0f : 1.0f) * (1.0f + f_mant) * (1 << (int)f_exp);
        return f;
    }
}

int main()
{
    int32_t deviceId = 0; // 根据实际设备ID填写
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 参数设置
    int64_t T = 8;
    int64_t H = 128;
    int64_t twoH = 2 * H;
    float clampLimit = 7.0f;

    // 创建输入输出形状
    std::vector<int64_t> gradYShape = {T, H};
    std::vector<int64_t> xShape = {T, twoH};
    std::vector<int64_t> weightShape = {T, 1};
    std::vector<int64_t> yOriginShape = {T, H};
    std::vector<int64_t> groupIndexShape = {4};
    std::vector<int64_t> gradXOutShape = {T, twoH};
    std::vector<int64_t> gradWeightOutShape = {T, 1};

    // 设备地址
    void *gradYDeviceAddr = nullptr;
    void *xDeviceAddr = nullptr;
    void *weightDeviceAddr = nullptr;
    void *yOriginDeviceAddr = nullptr;
    void *groupIndexDeviceAddr = nullptr;
    void *gradXOutDeviceAddr = nullptr;
    void *gradWeightOutDeviceAddr = nullptr;

    // aclTensor
    aclTensor *gradY = nullptr;
    aclTensor *x = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *yOrigin = nullptr;
    aclTensor *groupIndex = nullptr;
    aclTensor *gradXOut = nullptr;
    aclTensor *gradWeightOut = nullptr;

    // 创建 gradY tensor (BF16)
    std::vector<uint16_t> hostGradY(GetShapeSize(gradYShape), 0x3F80);
    ret = CreateAclTensor(hostGradY, gradYShape, &gradYDeviceAddr, aclDataType::ACL_BF16, &gradY);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 x tensor (BF16)
    std::vector<uint16_t> hostX(GetShapeSize(xShape), 0x3F80);
    ret = CreateAclTensor(hostX, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 weight tensor (FLOAT)
    std::vector<float> hostWeight(GetShapeSize(weightShape), 1.0f);
    ret = CreateAclTensor(hostWeight, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 yOrigin tensor (BF16)
    std::vector<uint16_t> hostYOrigin(GetShapeSize(yOriginShape), 0x3F80);
    ret = CreateAclTensor(hostYOrigin, yOriginShape, &yOriginDeviceAddr, aclDataType::ACL_BF16, &yOrigin);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 groupIndex tensor (INT64)
    std::vector<int64_t> hostGroupIndex(GetShapeSize(groupIndexShape), 2);
    ret = CreateAclTensor(hostGroupIndex, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT64, &groupIndex);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 gradXOut output tensor (BF16)
    std::vector<uint16_t> hostGradXOut(GetShapeSize(gradXOutShape), 0);
    ret = CreateAclTensor(hostGradXOut, gradXOutShape, &gradXOutDeviceAddr, aclDataType::ACL_BF16, &gradXOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 gradWeightOut output tensor (FLOAT)
    std::vector<float> hostGradWeightOut(GetShapeSize(gradWeightOutShape), 0.0f);
    ret = CreateAclTensor(hostGradWeightOut, gradWeightOutShape, &gradWeightOutDeviceAddr, aclDataType::ACL_FLOAT,
                          &gradWeightOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 1. 获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;

    ret = aclnnSwigluGroupGradGetWorkspaceSize(gradY, x, weight, yOrigin, groupIndex, clampLimit, gradXOut,
                                               gradWeightOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 2. 申请 workspace
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 3. 执行计算
    ret = aclnnSwigluGroupGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupGrad failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出结果 — gradXOut (BF16): 用 uint16_t 拷贝再转 float 打印
    auto gradXOutSize = GetShapeSize(gradXOutShape);
    std::vector<uint16_t> gradXOutData(gradXOutSize, 0);
    ret = aclrtMemcpy(gradXOutData.data(), gradXOutData.size() * sizeof(uint16_t), gradXOutDeviceAddr,
                      gradXOutSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradXOut from device to host failed. ERROR: %d\n", ret); return ret);

    // gradWeightOut (FLOAT): 用 float 直接拷贝
    auto gradWeightOutSize = GetShapeSize(gradWeightOutShape);
    std::vector<float> gradWeightOutData(gradWeightOutSize, 0.0f);
    ret = aclrtMemcpy(gradWeightOutData.data(), gradWeightOutData.size() * sizeof(float), gradWeightOutDeviceAddr,
                      gradWeightOutSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradWeightOut from device to host failed. ERROR: %d\n", ret);
              return ret);

    // 打印前10个结果
    for (int64_t i = 0; i < 10 && i < gradXOutSize; i++) {
        LOG_PRINT("gradXOut[%ld] is: %f\n", i, Bf16ToFloat(gradXOutData[i]));
    }
    for (int64_t i = 0; i < 10 && i < gradWeightOutSize; i++) {
        LOG_PRINT("gradWeightOut[%ld] is: %f\n", i, gradWeightOutData[i]);
    }

    // 6. 释放资源
    aclDestroyTensor(gradY);
    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(yOrigin);
    aclDestroyTensor(groupIndex);
    aclDestroyTensor(gradXOut);
    aclDestroyTensor(gradWeightOut);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtFree(gradYDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(yOriginDeviceAddr);
    aclrtFree(groupIndexDeviceAddr);
    aclrtFree(gradXOutDeviceAddr);
    aclrtFree(gradWeightOutDeviceAddr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
