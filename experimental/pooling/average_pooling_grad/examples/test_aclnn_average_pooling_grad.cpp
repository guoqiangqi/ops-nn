/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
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
    for (auto dim : shape) {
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
    const auto size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

void PrintVector(const char* name, const char* label, const std::vector<float>& data)
{
    LOG_PRINT("%s %s=[", name, label);
    for (size_t i = 0; i < data.size(); ++i) {
        LOG_PRINT("%.6f%s", data[i], i + 1 == data.size() ? "" : ", ");
    }
    LOG_PRINT("]\n");
}

int CheckResult(const char* name, void* outDeviceAddr, const std::vector<float>& expected)
{
    std::vector<float> actual(expected.size(), 0.0f);
    auto ret = aclrtMemcpy(actual.data(), actual.size() * sizeof(float), outDeviceAddr,
        expected.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);

    PrintVector(name, "actual", actual);
    PrintVector(name, "expected", expected);

    bool allMatch = true;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-5f) {
            LOG_PRINT("%s MISMATCH out[%zu]=%f expected=%f\n", name, i, actual[i], expected[i]);
            allMatch = false;
        }
    }

    if (!allMatch) {
        LOG_PRINT("%s TEST FAILED.\n", name);
        return ACL_ERROR_FAILURE;
    }

    LOG_PRINT("%s ALL PASSED.\n", name);
    return ACL_SUCCESS;
}

int RunCase(const char* name, aclrtStream stream, const std::vector<int64_t>& origInputShape,
    const std::vector<int64_t>& gradOutputShape, const std::vector<float>& gradOutputHostData,
    int64_t kernelH, int64_t kernelW, int64_t strideH, int64_t strideW,
    const std::vector<float>& expected)
{
    std::vector<float> gradInputHostData(GetShapeSize(origInputShape), 0.0f);

    void* gradOutputDeviceAddr = nullptr;
    aclTensor* gradOutput = nullptr;
    auto ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, ACL_FLOAT, &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* gradInputDeviceAddr = nullptr;
    aclTensor* gradInput = nullptr;
    ret = CreateAclTensor(gradInputHostData, origInputShape, &gradInputDeviceAddr, ACL_FLOAT, &gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* origInputShapeArray = aclCreateIntArray(origInputShape.data(), origInputShape.size());
    CHECK_RET(origInputShapeArray != nullptr, LOG_PRINT("aclCreateIntArray failed.\n"); return ACL_ERROR_FAILURE);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnAveragePoolingGradGetWorkspaceSize(origInputShapeArray, gradOutput,
        kernelH, kernelW, strideH, strideW, 0, 0, 0, 0, false, true, 0, gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAveragePoolingGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAveragePoolingGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAveragePoolingGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    ret = CheckResult(name, gradInputDeviceAddr, expected);

    aclDestroyTensor(gradOutput);
    aclDestroyTensor(gradInput);
    aclDestroyIntArray(origInputShapeArray);
    aclrtFree(gradOutputDeviceAddr);
    aclrtFree(gradInputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return ret;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = RunCase("overlap_stride1", stream,
        {1, 1, 3, 3}, {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}, 2, 2, 1, 1,
        {0.25f, 0.75f, 0.50f, 1.00f, 2.50f, 1.50f, 0.75f, 1.75f, 1.00f});
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = RunCase("no_overlap_stride2", stream,
        {1, 1, 4, 4}, {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}, 2, 2, 2, 2,
        {0.25f, 0.25f, 0.50f, 0.50f,
         0.25f, 0.25f, 0.50f, 0.50f,
         0.75f, 0.75f, 1.00f, 1.00f,
         0.75f, 0.75f, 1.00f, 1.00f});
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SUCCESS;
}
