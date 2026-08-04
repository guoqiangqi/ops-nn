/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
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
#include "aclnnop/aclnn_heaviside.h"

#define CHECK_RET(cond, expr) \
    do {                      \
        if (!(cond)) {        \
            expr;             \
        }                     \
    } while (0)

namespace {

std::vector<int64_t> MakeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t idx = static_cast<int64_t>(shape.size()) - 2; idx >= 0; --idx) {
        strides[static_cast<size_t>(idx)] = shape[static_cast<size_t>(idx + 1)] * strides[static_cast<size_t>(idx + 1)];
    }
    return strides;
}

aclTensor* CreateTensor(const std::vector<int64_t>& shape, void* deviceAddr)
{
    const auto strides = MakeStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), deviceAddr);
}

int RunExample()
{
    const std::vector<int64_t> shape = {2, 4};
    const std::vector<float> x = {-2.0F, -0.0F, 0.0F, 2.0F, -3.0F, 3.0F, 0.0F, -0.0F};
    const std::vector<float> values = {9.0F, 0.5F, -2.0F, 8.0F, 4.0F, 5.0F, 1.25F, -6.0F};
    const std::vector<float> expected = {0.0F, 0.5F, -2.0F, 1.0F, 0.0F, 1.0F, 1.25F, -6.0F};
    const size_t bytes = x.size() * sizeof(float);
    std::vector<float> output(expected.size());

    aclrtStream stream = nullptr;
    void* xDevice = nullptr;
    void* valuesDevice = nullptr;
    void* yDevice = nullptr;
    void* workspace = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* valuesTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclOpExecutor* executor = nullptr;
    uint64_t workspaceSize = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    initialized = true;
    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    deviceSet = true;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    ret = aclrtMalloc(&xDevice, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = aclrtMalloc(&valuesDevice, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = aclrtMalloc(&yDevice, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = aclrtMemcpy(xDevice, bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = aclrtMemcpy(valuesDevice, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    xTensor = CreateTensor(shape, xDevice);
    valuesTensor = CreateTensor(shape, valuesDevice);
    yTensor = CreateTensor(shape, yDevice);
    CHECK_RET(xTensor != nullptr && valuesTensor != nullptr && yTensor != nullptr, ret = ACL_ERROR_FAILURE;
              goto cleanup);

    ret = aclnnHeavisideGetWorkspaceSize(xTensor, valuesTensor, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    }
    ret = aclnnHeaviside(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    ret = aclrtMemcpy(output.data(), bytes, yDevice, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    for (size_t idx = 0; idx < expected.size(); ++idx) {
        if (std::fabs(output[idx] - expected[idx]) > 1e-6F) {
            std::fprintf(stderr, "heaviside mismatch at %zu: got %.8f, expected %.8f\n", idx, output[idx],
                         expected[idx]);
            ret = ACL_ERROR_FAILURE;
            goto cleanup;
        }
    }
    std::printf("heaviside example passed\n");

cleanup:
    if (xTensor != nullptr) {
        aclDestroyTensor(xTensor);
    }
    if (valuesTensor != nullptr) {
        aclDestroyTensor(valuesTensor);
    }
    if (yTensor != nullptr) {
        aclDestroyTensor(yTensor);
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    if (xDevice != nullptr) {
        aclrtFree(xDevice);
    }
    if (valuesDevice != nullptr) {
        aclrtFree(valuesDevice);
    }
    if (yDevice != nullptr) {
        aclrtFree(yDevice);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(0);
    }
    if (initialized) {
        aclFinalize();
    }
    return ret == ACL_SUCCESS ? 0 : 1;
}

} // namespace

int main() { return RunExample(); }
