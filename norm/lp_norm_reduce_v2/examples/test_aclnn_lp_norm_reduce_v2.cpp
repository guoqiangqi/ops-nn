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
 * \file test_aclnn_lp_norm_reduce_v2.cpp
 * \brief LpNormReduceV2 算子 aclnn 两段式调用样例
 *
 * 计算 y = sum(|x|^p)（p=2 平方和归约）。aclnn 接口由 OpDef 自动生成：
 *   aclnnLpNormReduceV2GetWorkspaceSize(x, p, axes, keepdim, epsilon, y,
 *                                       workspaceSize, executor)
 *   aclnnLpNormReduceV2(workspace, workspaceSize, executor, stream)
 */
#include <cmath>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn_lp_norm_reduce_v2.h"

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

int main()
{
    // 1. 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入 x [16, 300] fp32 与输出 y [16]
    //    y[i] = sum_j |x[i, j]|^2
    const std::vector<int64_t> xShape = {16, 300};
    const std::vector<int64_t> yShape = {16};
    const int64_t xNumel = GetShapeSize(xShape);
    std::vector<float> xHostData(xNumel);
    for (int64_t i = 0; i < xNumel; i++) {
        xHostData[i] = static_cast<float>((i % 17) - 8) * 0.5f; // [-4.0, 4.0] 周期数据
    }
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> yHostData(16, 0.0f);
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 属性：p=2，axes=[-1]，keepdim=false，epsilon=0（Reduce 段不参与计算）
    const double p = 2.0;
    const int64_t axesArray[1] = {-1};
    const aclIntArray* axes = aclCreateIntArray(axesArray, 1);
    const bool keepdim = false;
    const float epsilon = 0.0f;

    // 4. 第一段接口：GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnLpNormReduceV2GetWorkspaceSize(x, p, axes, keepdim, epsilon, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpNormReduceV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 5. 第二段接口：下发执行
    ret = aclnnLpNormReduceV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpNormReduceV2 failed. ERROR: %d\n", ret); return ret);

    // 6. 同步并取回结果
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    std::vector<float> result(16, 0.0f);
    ret = aclrtMemcpy(result.data(), result.size() * sizeof(result[0]), yDeviceAddr, result.size() * sizeof(result[0]),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);

    // 7. 校验（host 侧 golden）
    int failures = 0;
    for (int row = 0; row < 16; row++) {
        float golden = 0.0f;
        for (int col = 0; col < 300; col++) {
            const float v = xHostData[row * 300 + col];
            golden += v * v;
        }
        if (std::fabs(result[row] - golden) > 1e-3 * std::fabs(golden) + 1e-3) {
            failures++;
            LOG_PRINT("MISMATCH row=%d kernel=%f golden=%f\n", row, result[row], golden);
        }
    }
    if (failures == 0) {
        LOG_PRINT("LpNormReduceV2 aclnn sample PASS: all 16 rows match sum(|x|^2)\n");
    }

    // 8. 释放资源
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return failures == 0 ? 0 : 1;
}
