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
#include <cmath>
#include "aclnn_cross_entropy_loss_v2.h"
#include "aclnn_cross_entropy_loss_grad_v2.h"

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
    // 固定写法，初始化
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
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    if (Init(deviceId, &stream) != 0)
        return 1;
    std::vector<float> input(10, 0.0f), vec(2, 0.0f), upstream{1.0f, 0.5f}, gradient(10, 0.0f);
    std::vector<int64_t> labels{1, 4};
    void *xPtr = nullptr, *tPtr = nullptr, *lossPtr = nullptr, *lsePtr = nullptr, *gradPtr = nullptr, *dxPtr = nullptr;
    aclTensor *x = nullptr, *t = nullptr, *loss = nullptr, *lse = nullptr, *grad = nullptr, *dx = nullptr;
    auto cleanup = [&]() {
        for (auto tensor : {x, t, loss, lse, grad, dx})
            if (tensor != nullptr)
                aclDestroyTensor(tensor);
        for (auto ptr : {xPtr, tPtr, lossPtr, lsePtr, gradPtr, dxPtr})
            if (ptr != nullptr)
                aclrtFree(ptr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
    };
    if (CreateAclTensor(input, {2, 5}, &xPtr, ACL_FLOAT, &x) || CreateAclTensor(labels, {2}, &tPtr, ACL_INT64, &t) ||
        CreateAclTensor(vec, {2}, &lossPtr, ACL_FLOAT, &loss) || CreateAclTensor(vec, {2}, &lsePtr, ACL_FLOAT, &lse) ||
        CreateAclTensor(upstream, {2}, &gradPtr, ACL_FLOAT, &grad) ||
        CreateAclTensor(gradient, {2, 5}, &dxPtr, ACL_FLOAT, &dx)) {
        cleanup();
        return 1;
    }
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnCrossEntropyLossV2GetWorkspaceSize(x, t, -100, loss, lse, &size, &executor);
    void* workspace = nullptr;
    if (status != ACL_SUCCESS ||
        (size != 0 && aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)) {
        cleanup();
        return 1;
    }
    status = aclnnCrossEntropyLossV2(workspace, size, executor, stream);
    if (status == ACL_SUCCESS)
        status = aclrtSynchronizeStream(stream);
    if (workspace != nullptr)
        aclrtFree(workspace);
    if (status != ACL_SUCCESS) {
        cleanup();
        return 1;
    }
    workspace = nullptr;
    size = 0;
    status = aclnnCrossEntropyLossGradV2GetWorkspaceSize(x, t, grad, lse, -100, dx, &size, &executor);
    if (status != ACL_SUCCESS ||
        (size != 0 && aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)) {
        cleanup();
        return 1;
    }
    status = aclnnCrossEntropyLossGradV2(workspace, size, executor, stream);
    if (status == ACL_SUCCESS)
        status = aclrtSynchronizeStream(stream);
    if (workspace != nullptr)
        aclrtFree(workspace);
    if (status != ACL_SUCCESS) {
        cleanup();
        return 1;
    }
    if (aclrtMemcpy(vec.data(), vec.size() * sizeof(float), lossPtr, vec.size() * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        aclrtMemcpy(gradient.data(), gradient.size() * sizeof(float), dxPtr, gradient.size() * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        cleanup();
        return 1;
    }
    bool pass = true;
    for (int row = 0; row < 2; ++row) {
        pass = pass && std::abs(vec[row] - std::log(5.0f)) < 1e-6f;
        for (int col = 0; col < 5; ++col) {
            float expected = (0.2f - (col == labels[row] ? 1.0f : 0.0f)) * upstream[row];
            pass = pass && std::abs(gradient[row * 5 + col] - expected) < 1e-6f;
        }
    }
    std::cout << "CE V2 forward/backward " << (pass ? "PASS" : "FAIL") << std::endl;
    cleanup();
    return pass ? 0 : 1;
}
