/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_aclnn_hard_sigmoid.cpp
 * \brief HardSigmoid aclnn 两段式接口调用示例 (Ascend950 / arch35)
 *
 * 演示 aclnnHardsigmoid 的标准两段式调用流程：
 *   1. aclInit / aclrtSetDevice / aclrtCreateStream
 *   2. 构造输入输出 aclTensor
 *   3. aclnnHardsigmoidGetWorkspaceSize -> aclnnHardsigmoid
 *   4. 拷回 Host + 与 CPU Golden 对比验证
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_hardsigmoid.h"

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
        if (i <= 0) {
            return 0;
        }
        int64_t prev = shapeSize;
        shapeSize *= i;
        if (shapeSize / i != prev) {
            return -1; // overflow
        }
    }
    return shapeSize;
}

// CPU Golden: HardSigmoid(x) = max(0, min(1, x/6 + 0.5))
static void CpuGolden(const std::vector<float>& x, std::vector<float>& y)
{
    constexpr float kAlpha = 1.0f / 6.0f;
    constexpr float kBeta = 0.5f;
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        float v = kAlpha * x[i] + kBeta;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        y[i] = v;
    }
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
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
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
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // Construct input: values covering all three branches of HardSigmoid
    aclTensor* self = nullptr;
    void* selfDeviceAddr = nullptr;
    std::vector<int64_t> selfShape = {4, 8};
    std::vector<float> selfHostData = {
        -5.0f, -3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f,
         1.5f,  2.0f,  2.5f,  3.0f,  3.5f, 4.0f, 5.0f, 6.0f,
        -4.0f, -3.5f, -2.5f, -1.5f, -0.1f, 0.1f, 0.3f, 0.7f,
         1.2f,  1.8f,  2.2f,  2.8f,  3.2f, 3.8f, 4.5f, 5.5f
    };
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = {4, 8};
    std::vector<float> outHostData(selfHostData.size(), 0.0f);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardsigmoidGetWorkspaceSize(self, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardsigmoidGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnHardsigmoid(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardsigmoid failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Copy result back and verify against CPU golden
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0.0f);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(float),
        outDeviceAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);

    std::vector<float> golden;
    CpuGolden(selfHostData, golden);

    int errors = 0;
    constexpr float kAtol = 1e-4f;
    constexpr float kRtol = 1e-4f;
    for (size_t i = 0; i < resultData.size(); ++i) {
        float diff = std::fabs(resultData[i] - golden[i]);
        float thr = kAtol + kRtol * std::fabs(golden[i]);
        bool ok = diff <= thr;
        LOG_PRINT("hardsigmoid input[%zu]=%8.4f, npu=%8.6f, golden=%8.6f, diff=%8.6f %s\n",
                  i, selfHostData[i], resultData[i], golden[i], diff, ok ? "OK" : "FAIL");
        if (!ok) ++errors;
    }

    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclrtFree(selfDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (errors == 0) {
        LOG_PRINT("[RESULT] aclnnHardsigmoid PASS (%zu/%zu)\n", resultData.size(), resultData.size());
        return 0;
    }
    LOG_PRINT("[RESULT] aclnnHardsigmoid FAIL (%d/%zu mismatches)\n", errors, resultData.size());
    return 1;
}
