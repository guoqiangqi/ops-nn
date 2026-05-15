/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_average_pooling_grad.h"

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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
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

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void PrintResult(std::vector<int64_t>& dyShape, std::vector<int64_t>& dxShape,
                 void* dxDeviceAddr, const std::vector<float>& dyHostData,
                 int64_t kH, int64_t kW)
{
    int64_t N = dxShape[0], C = dxShape[1], H = dxShape[2], W = dxShape[3];
    int64_t H_out = dyShape[2], W_out = dyShape[3];
    int64_t dxTotal = GetShapeSize(dxShape);
    std::vector<float> dxData(dxTotal, 0);
    auto ret = aclrtMemcpy(
        dxData.data(), dxData.size() * sizeof(float), dxDeviceAddr,
        dxTotal * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return);

    float invArea = 1.0f / static_cast<float>(kH * kW);
    bool allMatch = true;
    int64_t errorsPrinted = 0;
    const int64_t MAX_ERRORS = 10;

    for (int64_t n = 0; n < N && allMatch; ++n) {
        for (int64_t c = 0; c < C && allMatch; ++c) {
            for (int64_t h_out = 0; h_out < H_out; ++h_out) {
                for (int64_t w_out = 0; w_out < W_out; ++w_out) {
                    int64_t dyIdx = ((n * C + c) * H_out + h_out) * W_out + w_out;
                    float expected = dyHostData[dyIdx] * invArea;

                    for (int64_t i = 0; i < kH; ++i) {
                        for (int64_t j = 0; j < kW; ++j) {
                            int64_t h = h_out * kH + i;
                            int64_t w = w_out * kW + j;
                            int64_t dxIdx = ((n * C + c) * H + h) * W + w;
                            float actual = dxData[dxIdx];

                            if (std::abs(actual - expected) > 1e-5f) {
                                allMatch = false;
                                if (errorsPrinted < MAX_ERRORS) {
                                    LOG_PRINT("MISMATCH dx[%ld,%ld,%ld,%ld]=%f expected=%f (dy[%ld,%ld,%ld,%ld]=%f)\n",
                                        n, c, h, w, actual, expected,
                                        n, c, h_out, w_out, dyHostData[dyIdx]);
                                    errorsPrinted++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (allMatch) {
        // 打印前几个元素
        LOG_PRINT("ALL PASSED. dx first 16 elements:\n");
        for (int64_t i = 0; i < std::min(static_cast<int64_t>(16), dxTotal); ++i) {
            LOG_PRINT("  dx[%ld] = %f\n", i, dxData[i]);
        }
    } else {
        LOG_PRINT("TEST FAILED with %ld errors shown.\n", errorsPrinted);
    }
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // dy shape: [N=2, C=3, H_out=4, W_out=4]
    std::vector<int64_t> dyShape = {2, 3, 4, 4};
    int64_t dySize = GetShapeSize(dyShape);

    // dx shape: [2, 3, H=8, W=8]  (kernel=2x2, stride=2, pad=0)
    // H = (4-1)*2 + 2 - 0 = 8, W = (4-1)*2 + 2 - 0 = 8
    std::vector<int64_t> dxShape = {2, 3, 8, 8};
    int64_t dxSize = GetShapeSize(dxShape);

    // dy 数据: 逐位置递增，方便验证扩散结果
    std::vector<float> dyHostData(dySize);
    for (int64_t i = 0; i < dySize; ++i) {
        dyHostData[i] = static_cast<float>(i + 1);
    }

    void* dyDeviceAddr = nullptr;
    aclTensor* dy = nullptr;
    ret = CreateAclTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // dx 初始化为 0
    std::vector<float> dxHostData(dxSize, 0.0f);
    void* dxDeviceAddr = nullptr;
    aclTensor* dx = nullptr;
    ret = CreateAclTensor(dxHostData, dxShape, &dxDeviceAddr, aclDataType::ACL_FLOAT, &dx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // pool 属性
    int64_t kH = 2, kW = 2;
    std::vector<int64_t> kernelSize = {kH, kW};
    aclIntArray* kernelSizeArray = aclCreateIntArray(kernelSize.data(), kernelSize.size());

    std::vector<int64_t> strides = {2, 2};
    aclIntArray* stridesArray = aclCreateIntArray(strides.data(), strides.size());

    std::vector<int64_t> pads = {0, 0};
    aclIntArray* padsArray = aclCreateIntArray(pads.data(), pads.size());

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnAveragePoolingGradGetWorkspaceSize(
        dy, kernelSizeArray, stridesArray, padsArray, dx, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAveragePoolingGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAveragePoolingGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAveragePoolingGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 验证结果
    PrintResult(dyShape, dxShape, dxDeviceAddr, dyHostData, kH, kW);

    // 清理
    aclDestroyTensor(dy);
    aclDestroyTensor(dx);
    aclDestroyIntArray(kernelSizeArray);
    aclDestroyIntArray(stridesArray);
    aclDestroyIntArray(padsArray);

    aclrtFree(dyDeviceAddr);
    aclrtFree(dxDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
